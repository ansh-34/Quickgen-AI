"""End-to-end Document-to-MCQ evaluation adapter for compared Seq2Seq models."""

from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch

from src.config import (
    DEFAULT_TOP_K_KEYWORDS,
    DEFAULT_TOP_N_SENTENCES,
    PROJECT_ROOT,
    TOTAL_MCQ_OPTIONS,
    get_logger,
)
from src.end_to_end import QuizGenFullPipeline
from src.mcq_generation.mcq_builder import MCQBuilder
from src.model_comparison.model_config import (
    COMPARISON_OUTPUT_DIR,
    DEFAULT_DECODING_SETTINGS,
    DecodingSettings,
    ModelSpec,
    get_model_spec,
)
from src.model_comparison.model_loader import LoadedComparisonModel, load_comparison_model
from src.pipeline import QuizGenNLPPipeline
from src.question_generation.inference import QuestionGenerator
from src.question_generation.integration import Phase1Phase2Integrator
from src.question_generation.tokenizer import QuestionTokenizer

logger = get_logger("ComparisonMCQEvaluator")

DEFAULT_EVALUATION_DOCUMENTS: Tuple[Path, ...] = (
    PROJECT_ROOT / "sample_lecture_notes.pdf",
    PROJECT_ROOT / "tests" / "fixtures" / "earth_space_biology_notes.docx",
)


class ComparisonQuestionGenerator(QuestionGenerator):
    """Lightweight QuestionGenerator adapter initialized from LoadedComparisonModel.

    Reuses Phase 2's post-processing, interrogative normalization, quality scoring,
    and regeneration logic across any Seq2Seq family (T5, FLAN-T5, BART) without
    modifying `src/question_generation/inference.py` or triggering hub downloads.
    """

    def __init__(
        self,
        loaded_model: LoadedComparisonModel,
        decoding_settings: Optional[DecodingSettings] = None,
    ) -> None:
        decoding = decoding_settings or loaded_model.spec.decoding_settings or DEFAULT_DECODING_SETTINGS
        self.loaded = loaded_model
        self.device = loaded_model.device
        self.max_input_length = decoding.max_input_length
        self.max_target_length = decoding.max_new_tokens
        self.default_num_beams = decoding.num_beams
        self.model_path = loaded_model.checkpoint_dir
        self.model = loaded_model.model
        self.model.eval()
        self.tokenizer = QuestionTokenizer(
            tokenizer=loaded_model.tokenizer,
            max_input_length=decoding.max_input_length,
            max_target_length=decoding.max_new_tokens,
        )


@dataclass(frozen=True)
class DocumentMCQMetrics:
    """MCQ generation metrics for a single educational document and model."""

    document_name: str
    document_path: str
    total_sentences: int
    important_sentences: int
    generated_questions: int
    total_mcqs_processed: int
    accepted_mcqs: int
    rejected_mcqs: int
    acceptance_rate_pct: float
    four_unique_options_compliant: int
    single_correct_answer_compliant: int
    mean_validation_score: float
    difficulty_distribution: Dict[str, int]
    rejection_reason_counts: Dict[str, int]
    runtime_seconds: float
    sample_accepted_mcqs: List[Dict[str, Any]]
    sample_rejected_mcqs: List[Dict[str, Any]]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _audit_accepted_mcq_structure(mcq: Dict[str, Any]) -> Tuple[bool, bool]:
    """Checks 4-unique-options invariant and single-correct-answer match on one MCQ."""
    options = mcq.get("options") or []
    norm_options = [str(opt).strip().lower() for opt in options if str(opt).strip()]
    four_unique = len(options) == TOTAL_MCQ_OPTIONS and len(set(norm_options)) == TOTAL_MCQ_OPTIONS

    correct = str(mcq.get("correct_answer", "")).strip().lower()
    matches = sum(1 for opt in norm_options if opt == correct)
    single_correct = bool(correct) and matches == 1
    return four_unique, single_correct


def evaluate_model_end_to_end_mcqs(
    model_key_or_spec: Union[str, ModelSpec],
    document_paths: Optional[Sequence[Union[str, Path]]] = None,
    max_questions: Optional[int] = None,
    checkpoint_dir: Optional[Union[str, Path]] = None,
    device: Optional[Union[str, torch.device]] = None,
    save_report: bool = True,
    output_dir: Optional[Path] = None,
    loaded_model: Optional[LoadedComparisonModel] = None,
    top_k_keywords: int = DEFAULT_TOP_K_KEYWORDS,
    top_n_sentences: int = DEFAULT_TOP_N_SENTENCES,
    max_distractor_retries: int = 2,
) -> Dict[str, Any]:
    """Runs Phase 1 -> Compared Seq2Seq QG -> Phase 3 MCQ pipeline on benchmark documents."""
    spec = (
        model_key_or_spec
        if isinstance(model_key_or_spec, ModelSpec)
        else get_model_spec(model_key_or_spec)
    )
    loaded = loaded_model or load_comparison_model(
        model_key_or_spec=spec,
        checkpoint_dir=checkpoint_dir,
        device=device,
        local_files_only=True,
        allow_download=False,
        is_trainable=False,
    )
    decoding = spec.decoding_settings or DEFAULT_DECODING_SETTINGS

    docs = [Path(p).resolve() for p in (document_paths or DEFAULT_EVALUATION_DOCUMENTS)]
    missing_docs = [str(p) for p in docs if not p.is_file()]
    if missing_docs:
        raise FileNotFoundError(f"Evaluation document(s) not found: {missing_docs}")

    generator = ComparisonQuestionGenerator(loaded_model=loaded, decoding_settings=decoding)
    nlp_pipeline = QuizGenNLPPipeline(
        top_k_keywords=top_k_keywords,
        top_n_sentences=top_n_sentences,
        keyword_method="tfidf",
    )
    integrator = Phase1Phase2Integrator(generator=generator)
    mcq_builder = MCQBuilder(max_distractor_retries=max_distractor_retries)

    full_pipeline = QuizGenFullPipeline(
        model_path=loaded.checkpoint_dir,
        nlp_pipeline=nlp_pipeline,
        integrator=integrator,
        mcq_builder=mcq_builder,
    )

    doc_metrics: List[DocumentMCQMetrics] = []
    agg_diff: Counter[str] = Counter()
    agg_rejections: Counter[str] = Counter()
    all_val_scores: List[float] = []
    total_runtime = 0.0

    for doc_path in docs:
        start = time.perf_counter()
        result = full_pipeline.run_on_file(
            file_path=doc_path,
            max_questions=max_questions,
            num_beams=decoding.num_beams,
            save_intermediate_json=False,
            save_final_json=False,
        )
        runtime = time.perf_counter() - start
        total_runtime += runtime

        all_mcqs = list(result.get("mcqs", []))
        accepted = [m for m in all_mcqs if m.get("status") == "validated"]
        rejected = [m for m in all_mcqs if m.get("status") != "validated"]

        four_unique_ok = 0
        single_correct_ok = 0
        doc_val_scores: List[float] = []
        doc_diff: Counter[str] = Counter()
        doc_rejections: Counter[str] = Counter()

        for mcq in accepted:
            ok_4, ok_1 = _audit_accepted_mcq_structure(mcq)
            four_unique_ok += int(ok_4)
            single_correct_ok += int(ok_1)
            doc_diff[str(mcq.get("difficulty", "Unknown"))] += 1
            score = float(mcq.get("validation_score", 0.0))
            doc_val_scores.append(score)
            all_val_scores.append(score)

        for mcq in rejected:
            errors = mcq.get("errors") or ["unspecified_rejection"]
            for err in errors:
                doc_rejections[str(err)] += 1

        agg_diff.update(doc_diff)
        agg_rejections.update(doc_rejections)

        processed_cnt = int(result.get("total_mcqs_processed", len(all_mcqs)))
        acc_cnt = len(accepted)
        rej_cnt = len(rejected)
        acceptance_rate = round((acc_cnt / processed_cnt) * 100.0, 2) if processed_cnt else 0.0
        mean_val = round(sum(doc_val_scores) / len(doc_val_scores), 2) if doc_val_scores else 0.0

        phase1_summary = result.get("phase1_summary", {})
        phase2_summary = result.get("phase2_summary", {})

        doc_metrics.append(
            DocumentMCQMetrics(
                document_name=str(result.get("document_name", doc_path.name)),
                document_path=str(doc_path),
                total_sentences=int(phase1_summary.get("total_sentences", 0)),
                important_sentences=int(phase1_summary.get("important_sentences_count", 0)),
                generated_questions=int(phase2_summary.get("total_questions_generated", 0)),
                total_mcqs_processed=processed_cnt,
                accepted_mcqs=acc_cnt,
                rejected_mcqs=rej_cnt,
                acceptance_rate_pct=acceptance_rate,
                four_unique_options_compliant=four_unique_ok,
                single_correct_answer_compliant=single_correct_ok,
                mean_validation_score=mean_val,
                difficulty_distribution=dict(sorted(doc_diff.items())),
                rejection_reason_counts=dict(sorted(doc_rejections.items())),
                runtime_seconds=round(runtime, 4),
                sample_accepted_mcqs=[
                    {
                        "question": m.get("question"),
                        "options": m.get("options"),
                        "correct_answer": m.get("correct_answer"),
                        "difficulty": m.get("difficulty"),
                        "validation_score": m.get("validation_score"),
                    }
                    for m in accepted[:3]
                ],
                sample_rejected_mcqs=[
                    {
                        "question": m.get("question"),
                        "correct_answer": m.get("correct_answer"),
                        "errors": m.get("errors"),
                    }
                    for m in rejected[:3]
                ],
            )
        )

    tot_generated = sum(d.generated_questions for d in doc_metrics)
    tot_processed = sum(d.total_mcqs_processed for d in doc_metrics)
    tot_accepted = sum(d.accepted_mcqs for d in doc_metrics)
    tot_rejected = sum(d.rejected_mcqs for d in doc_metrics)
    tot_four_unique = sum(d.four_unique_options_compliant for d in doc_metrics)
    tot_single_correct = sum(d.single_correct_answer_compliant for d in doc_metrics)

    payload: Dict[str, Any] = {
        "model_key": spec.key,
        "display_name": spec.display_name,
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_metadata": loaded.metadata,
        "decoding_settings": decoding.to_dict(),
        "documents": [d.to_dict() for d in doc_metrics],
        "aggregate": {
            "documents_count": len(doc_metrics),
            "total_generated_questions": tot_generated,
            "total_mcqs_processed": tot_processed,
            "accepted_mcqs": tot_accepted,
            "rejected_mcqs": tot_rejected,
            "acceptance_rate_pct": round((tot_accepted / tot_processed) * 100.0, 2) if tot_processed else 0.0,
            "four_unique_options_compliance_pct": (
                round((tot_four_unique / tot_accepted) * 100.0, 2) if tot_accepted else 0.0
            ),
            "single_correct_answer_compliance_pct": (
                round((tot_single_correct / tot_accepted) * 100.0, 2) if tot_accepted else 0.0
            ),
            "mean_validation_score": round(sum(all_val_scores) / len(all_val_scores), 2) if all_val_scores else 0.0,
            "difficulty_distribution": dict(sorted(agg_diff.items())),
            "rejection_reason_counts": dict(sorted(agg_rejections.items())),
            "total_runtime_seconds": round(total_runtime, 4),
        },
    }

    if save_report:
        target_dir = Path(output_dir or (COMPARISON_OUTPUT_DIR / "mcq_eval")).resolve()
        target_dir.mkdir(parents=True, exist_ok=True)
        out_path = target_dir / f"{spec.key}_mcq_eval.json"
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        payload["mcq_eval_file"] = str(out_path)
        logger.info("Saved end-to-end MCQ evaluation for '%s' to %s", spec.key, out_path)

    return payload
