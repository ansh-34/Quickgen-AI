"""Shared batched Seq2Seq question generation inference for model comparison."""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Union

import torch

from src.config import get_logger
from src.model_comparison.dataset_loader import ComparisonDatasetLoader, PreparedQARecord
from src.model_comparison.model_config import (
    COMPARISON_OUTPUT_DIR,
    DEFAULT_DECODING_SETTINGS,
    DecodingSettings,
    ModelSpec,
    format_qg_prompt,
    get_model_spec,
)
from src.model_comparison.model_loader import LoadedComparisonModel, load_comparison_model
from src.question_generation.inference import QuestionGenerator

logger = get_logger("ComparisonInference")


@dataclass(frozen=True)
class InferencePredictionRecord:
    """Single prediction record holding both raw and post-processed QG outputs."""

    index: int
    split: str
    context: str
    answer: str
    reference_question: str
    prompt: str
    raw_prediction: str
    processed_prediction: str
    batch_latency_ms: float

    def to_dict(self) -> Dict[str, Any]:
        """Serializes record to a JSON-compliant dict."""
        return asdict(self)


def postprocess_generated_question(raw_question: str, answer: str, context: str) -> str:
    """Applies the exact QuizGen Phase 2 post-processing without modifying source pipelines."""
    cleaned = QuestionGenerator._post_process_question(raw_question)
    if not cleaned:
        return ""
    return QuestionGenerator.normalize_interrogative_word(
        question=cleaned,
        answer=answer,
        context=context,
    )


class ComparisonInferenceRunner:
    """Runs deterministic batched generation across any comparison Seq2Seq checkpoint."""

    def __init__(
        self,
        model_key_or_spec: Union[str, ModelSpec],
        checkpoint_dir: Optional[Union[str, Path]] = None,
        device: Optional[Union[str, torch.device]] = None,
        decoding_settings: Optional[DecodingSettings] = None,
        output_dir: Optional[Path] = None,
        local_files_only: bool = True,
        loaded_model: Optional[LoadedComparisonModel] = None,
    ) -> None:
        self.spec = (
            model_key_or_spec
            if isinstance(model_key_or_spec, ModelSpec)
            else get_model_spec(model_key_or_spec)
        )
        self.decoding = decoding_settings or self.spec.decoding_settings or DEFAULT_DECODING_SETTINGS
        self.output_dir = Path(output_dir or (COMPARISON_OUTPUT_DIR / "predictions")).resolve()
        self.loaded = loaded_model or load_comparison_model(
            model_key_or_spec=self.spec,
            checkpoint_dir=checkpoint_dir,
            device=device,
            local_files_only=local_files_only,
            allow_download=False,
            is_trainable=False,
        )
        self.loaded.model.eval()

    def generate_batch(
        self,
        records: Sequence[PreparedQARecord],
    ) -> List[InferencePredictionRecord]:
        """Generates raw and post-processed questions for one batch with identical settings."""
        if not records:
            return []

        prompts = [format_qg_prompt(r.context, r.answer, self.spec.prompt_template) for r in records]
        encoded = self.loaded.tokenizer(
            prompts,
            max_length=self.decoding.max_input_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(self.loaded.device)
        attention_mask = encoded["attention_mask"].to(self.loaded.device)

        gen_kwargs: Dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": self.decoding.max_new_tokens,
            "num_beams": self.decoding.num_beams,
            "early_stopping": self.decoding.early_stopping,
            "no_repeat_ngram_size": self.decoding.no_repeat_ngram_size,
            "length_penalty": self.decoding.length_penalty,
            "do_sample": self.decoding.do_sample,
            "use_cache": True,
        }

        start = time.perf_counter()
        with torch.inference_mode():
            output_ids = self.loaded.model.generate(**gen_kwargs)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        per_sample_ms = round(elapsed_ms / len(records), 4)

        raw_decoded = self.loaded.tokenizer.batch_decode(output_ids, skip_special_tokens=True)
        batch_results: List[InferencePredictionRecord] = []
        for rec, prompt, raw_text in zip(records, prompts, raw_decoded):
            raw_clean = str(raw_text).strip()
            processed = postprocess_generated_question(raw_clean, answer=rec.answer, context=rec.context)
            batch_results.append(
                InferencePredictionRecord(
                    index=rec.index,
                    split=rec.split,
                    context=rec.context,
                    answer=rec.answer,
                    reference_question=rec.question,
                    prompt=prompt,
                    raw_prediction=raw_clean,
                    processed_prediction=processed,
                    batch_latency_ms=per_sample_ms,
                )
            )
        return batch_results

    def run_on_records(
        self,
        records: Sequence[PreparedQARecord],
        batch_size: int = 16,
        subset_name: str = "test_full",
        save_predictions: bool = True,
        output_path: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """Runs inference over all supplied records and optionally writes structured JSON."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")

        all_predictions: List[InferencePredictionRecord] = []
        wall_start = time.perf_counter()
        for start_idx in range(0, len(records), batch_size):
            chunk = records[start_idx : start_idx + batch_size]
            all_predictions.extend(self.generate_batch(chunk))
        total_seconds = time.perf_counter() - wall_start

        count = len(all_predictions)
        mean_latency_ms = round((total_seconds * 1000.0 / count), 4) if count else 0.0
        throughput = round((count / total_seconds), 4) if total_seconds > 0 and count else 0.0

        payload: Dict[str, Any] = {
            "model_key": self.spec.key,
            "display_name": self.spec.display_name,
            "subset_name": subset_name,
            "total_samples": count,
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "device": str(self.loaded.device),
            "batch_size": batch_size,
            "prompt_template": self.spec.prompt_template,
            "decoding_settings": self.decoding.to_dict(),
            "model_metadata": self.loaded.metadata,
            "timing": {
                "total_inference_seconds": round(total_seconds, 4),
                "mean_latency_ms_per_sample": mean_latency_ms,
                "throughput_samples_per_sec": throughput,
            },
            "predictions": [item.to_dict() for item in all_predictions],
        }

        if save_predictions:
            target_path = (
                Path(output_path).resolve()
                if output_path is not None
                else self.output_dir / f"{self.spec.key}_{subset_name}_predictions.json"
            )
            target_path.parent.mkdir(parents=True, exist_ok=True)
            target_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
            payload["predictions_file"] = str(target_path)
            logger.info(
                "Saved %d comparison predictions for '%s' (%s) to %s",
                count,
                self.spec.key,
                subset_name,
                target_path,
            )

        return payload


def run_test_inference_with_sensitivity(
    model_key: str,
    batch_size: int = 16,
    limit: Optional[int] = None,
    checkpoint_dir: Optional[Union[str, Path]] = None,
    device: Optional[Union[str, torch.device]] = None,
    dataset_loader: Optional[ComparisonDatasetLoader] = None,
    output_dir: Optional[Path] = None,
    save_predictions: bool = True,
) -> Dict[str, Dict[str, Any]]:
    """Runs primary 884-row inference and derives the 878-row zero-question-overlap subset."""
    loader = dataset_loader or ComparisonDatasetLoader()
    full_records = loader.get_test_pairs(limit=limit, exclude_train_val_question_overlap=False)
    sensitivity_records = loader.get_test_pairs(limit=None, exclude_train_val_question_overlap=True)
    sensitivity_indices = {r.index for r in sensitivity_records}

    runner = ComparisonInferenceRunner(
        model_key_or_spec=model_key,
        checkpoint_dir=checkpoint_dir,
        device=device,
        output_dir=output_dir,
    )
    full_payload = runner.run_on_records(
        records=full_records,
        batch_size=batch_size,
        subset_name="test_full",
        save_predictions=save_predictions,
    )

    sens_preds = [
        row for row in full_payload["predictions"] if row["index"] in sensitivity_indices
    ]
    sens_count = len(sens_preds)
    sens_total_ms = sum(float(row["batch_latency_ms"]) for row in sens_preds)
    sens_total_sec = sens_total_ms / 1000.0
    sens_payload: Dict[str, Any] = {
        **full_payload,
        "subset_name": "test_sensitivity",
        "total_samples": sens_count,
        "excluded_overlap_count": len(full_records) - sens_count,
        "timing": {
            "total_inference_seconds": round(sens_total_sec, 4),
            "mean_latency_ms_per_sample": round(sens_total_ms / sens_count, 4) if sens_count else 0.0,
            "throughput_samples_per_sec": round(sens_count / sens_total_sec, 4) if sens_total_sec > 0 else 0.0,
        },
        "predictions": sens_preds,
    }

    if save_predictions:
        target_dir = Path(output_dir or (COMPARISON_OUTPUT_DIR / "predictions")).resolve()
        sens_path = target_dir / f"{runner.spec.key}_test_sensitivity_predictions.json"
        sens_path.parent.mkdir(parents=True, exist_ok=True)
        sens_path.write_text(json.dumps(sens_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        sens_payload["predictions_file"] = str(sens_path)

    return {"test_full": full_payload, "test_sensitivity": sens_payload}
