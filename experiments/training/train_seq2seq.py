"""Unified Stage 3 Seq2Seq trainer for T5-base, FLAN-T5-base, and BART-base.

Strict experimental controls:
- Refuses to train or overwrite the read-only T5-small baseline checkpoint.
- Uses ONLY prepared train (10,480) and validation (887) splits; test split (884)
  is never accessed during training or model selection.
- Enforces EarlyStoppingCallback on validation loss and loads best checkpoint at end.
- Logs every hyperparameter adjustment honestly alongside GPU/peak-memory telemetry,
  training history, trainer_state.json, and training_metadata.json.
"""

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import gc
import inspect
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

from datasets import Dataset
import torch
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    set_seed,
)
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.config import PROJECT_ROOT as CONFIG_PROJECT_ROOT, get_logger
from src.model_comparison.dataset_loader import ComparisonDatasetLoader, PreparedQARecord
from src.model_comparison.model_config import EXPERIMENTS_CONFIG_DIR, get_model_spec
from src.model_comparison.model_loader import (
    assert_writable_checkpoint_dir,
    load_comparison_model,
)

logger = get_logger("Stage3Trainer")


@dataclass(frozen=True)
class ResolvedPrecision:
    """Resolved mixed-precision flags with explicit record of any fallback reason."""

    requested_precision: str
    actual_precision: str
    fp16: bool
    bf16: bool
    adjustment: Optional[Dict[str, str]]


def load_training_yaml(config_path: Path) -> Dict[str, Any]:
    """Loads and validates a YAML training configuration file."""
    path = Path(config_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Training config YAML not found: {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "model_key" not in data or "training" not in data:
        raise ValueError(f"Invalid Stage 3 YAML training config schema: {path}")
    return data


def _resolve_precision(
    requested_precision: str,
    require_gpu: bool,
    allow_cpu: bool,
) -> ResolvedPrecision:
    """Validates CUDA availability and mixed-precision support without silent changes."""
    req = str(requested_precision or "fp16").strip().lower()
    has_cuda = torch.cuda.is_available()

    if not has_cuda:
        if require_gpu and not allow_cpu:
            raise RuntimeError(
                "CUDA GPU is not available (torch.cuda.is_available() == False). "
                "Full 4-epoch fine-tuning of T5-base/FLAN-T5-base/BART-base requires a GPU environment "
                "(e.g., Colab/Kaggle GPU). Pass --allow-cpu only for small synthetic verification runs."
            )
        adjustment = None
        if req != "fp32":
            adjustment = {
                "parameter": "precision",
                "requested": req,
                "actual": "fp32",
                "reason": "CUDA unavailable; CPU Trainer does not support CUDA fp16/bf16.",
            }
            logger.warning("Precision adjusted %s -> fp32 (%s)", req, adjustment["reason"])
        return ResolvedPrecision(req, "fp32", fp16=False, bf16=False, adjustment=adjustment)

    if req == "bf16":
        if torch.cuda.is_bf16_supported():
            return ResolvedPrecision(req, "bf16", fp16=False, bf16=True, adjustment=None)
        adjustment = {
            "parameter": "precision",
            "requested": "bf16",
            "actual": "fp32",
            "reason": (
                "GPU does not support native bf16; using fp32 instead of fp16 to prevent "
                "FLAN-T5 activation overflow."
            ),
        }
        logger.warning("Precision adjusted bf16 -> fp32 (%s)", adjustment["reason"])
        return ResolvedPrecision(req, "fp32", fp16=False, bf16=False, adjustment=adjustment)

    if req == "fp16":
        return ResolvedPrecision(req, "fp16", fp16=True, bf16=False, adjustment=None)

    return ResolvedPrecision(req, "fp32", fp16=False, bf16=False, adjustment=None)


def _get_git_commit() -> Optional[str]:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(CONFIG_PROJECT_ROOT),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or None
    except Exception:
        return None


def _collect_hardware_telemetry(reset_peak: bool = False) -> Dict[str, Any]:
    has_cuda = bool(torch.cuda.is_available())
    telemetry: Dict[str, Any] = {
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "cuda_available": has_cuda,
        "cuda_version": getattr(torch.version, "cuda", None),
        "cpu_count": os.cpu_count(),
        "gpu_count": torch.cuda.device_count() if has_cuda else 0,
        "gpu_name": torch.cuda.get_device_name(0) if has_cuda else None,
        "total_vram_gb": None,
        "peak_gpu_memory_allocated_mb": None,
        "peak_gpu_memory_reserved_mb": None,
    }
    if has_cuda:
        props = torch.cuda.get_device_properties(0)
        telemetry["total_vram_gb"] = round(props.total_memory / (1024**3), 2)
        if reset_peak:
            torch.cuda.reset_peak_memory_stats()
        else:
            telemetry["peak_gpu_memory_allocated_mb"] = round(
                torch.cuda.max_memory_allocated() / (1024**2), 2
            )
            telemetry["peak_gpu_memory_reserved_mb"] = round(
                torch.cuda.max_memory_reserved() / (1024**2), 2
            )
    return telemetry


def _tokenize_records(
    records: Sequence[PreparedQARecord],
    tokenizer: Any,
    max_input_length: int,
    max_target_length: int,
) -> Dataset:
    sources = [r.source_text for r in records]
    targets = [r.target_text for r in records]
    raw_ds = Dataset.from_dict({"source_text": sources, "target_text": targets})

    def _preprocess(batch: Dict[str, List[str]]) -> Dict[str, Any]:
        model_inputs = tokenizer(
            batch["source_text"],
            max_length=max_input_length,
            truncation=True,
        )
        labels = tokenizer(
            text_target=batch["target_text"],
            max_length=max_target_length,
            truncation=True,
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    return raw_ds.map(
        _preprocess,
        batched=True,
        remove_columns=["source_text", "target_text"],
        desc="Tokenizing split",
    )


def _build_training_arguments(
    checkpoints_dir: Path,
    training_cfg: Dict[str, Any],
    precision: ResolvedPrecision,
    total_train_rows: int,
) -> Seq2SeqTrainingArguments:
    """Constructs Seq2SeqTrainingArguments compatible with Transformers 4.x and 5.x."""
    batch_size = int(training_cfg["per_device_train_batch_size"])
    eval_batch_size = int(training_cfg["per_device_eval_batch_size"])
    grad_accum = int(training_cfg["gradient_accumulation_steps"])
    epochs = int(training_cfg["num_train_epochs"])
    lr = float(training_cfg["learning_rate"])
    weight_decay = float(training_cfg["weight_decay"])
    warmup_ratio = float(training_cfg["warmup_ratio"])
    seed = int(training_cfg["seed"])

    sig_params = inspect.signature(Seq2SeqTrainingArguments.__init__).parameters
    kwargs: Dict[str, Any] = {
        "output_dir": str(checkpoints_dir),
        "learning_rate": lr,
        "num_train_epochs": epochs,
        "per_device_train_batch_size": batch_size,
        "per_device_eval_batch_size": eval_batch_size,
        "gradient_accumulation_steps": grad_accum,
        "weight_decay": weight_decay,
        "fp16": precision.fp16,
        "bf16": precision.bf16,
        "seed": seed,
        "save_strategy": str(training_cfg.get("save_strategy", "epoch")),
        "save_total_limit": int(training_cfg.get("save_total_limit", 2)),
        "logging_steps": int(training_cfg.get("logging_steps", 50)),
        "load_best_model_at_end": bool(training_cfg.get("load_best_model_at_end", True)),
        "metric_for_best_model": str(training_cfg.get("metric_for_best_model", "eval_loss")),
        "greater_is_better": bool(training_cfg.get("greater_is_better", False)),
        "predict_with_generate": bool(training_cfg.get("predict_with_generate", False)),
        "generation_max_length": int(training_cfg["max_target_length"]),
        "generation_num_beams": int(training_cfg.get("generation_num_beams", 4)),
        "report_to": "none",
    }

    if "eval_strategy" in sig_params:
        kwargs["eval_strategy"] = str(training_cfg.get("eval_strategy", "epoch"))
    elif "evaluation_strategy" in sig_params:
        kwargs["evaluation_strategy"] = str(training_cfg.get("eval_strategy", "epoch"))

    steps_per_epoch = max(1, math.ceil(total_train_rows / max(1, batch_size * grad_accum)))
    total_optim_steps = max(1, steps_per_epoch * epochs)
    if "warmup_ratio" in sig_params:
        kwargs["warmup_ratio"] = warmup_ratio
    elif "warmup_steps" in sig_params:
        kwargs["warmup_steps"] = int(round(total_optim_steps * warmup_ratio))

    if "use_cpu" in sig_params and not torch.cuda.is_available():
        kwargs["use_cpu"] = True

    return Seq2SeqTrainingArguments(**kwargs)


def train_single_model(
    config_path: Path,
    output_root_override: Optional[Path] = None,
    best_model_dir_override: Optional[Path] = None,
    model_source_override: Optional[str] = None,
    dataset_loader: Optional[ComparisonDatasetLoader] = None,
    require_gpu: bool = True,
    allow_cpu: bool = False,
    local_files_only: bool = False,
    max_train_samples: Optional[int] = None,
    max_val_samples: Optional[int] = None,
    epochs_override: Optional[int] = None,
) -> Dict[str, Any]:
    """Fine-tunes one candidate Seq2Seq model on train/val prepared splits and saves best checkpoint."""
    cfg = load_training_yaml(config_path)
    model_key = str(cfg["model_key"])
    spec = get_model_spec(model_key)
    if spec.is_baseline_readonly:
        raise PermissionError(
            f"Refusing to train read-only baseline model '{spec.key}'."
        )

    output_root = (
        Path(output_root_override).resolve()
        if output_root_override is not None
        else (CONFIG_PROJECT_ROOT / cfg["output_root"]).resolve()
    )
    best_model_dir = (
        Path(best_model_dir_override).resolve()
        if best_model_dir_override is not None
        else (CONFIG_PROJECT_ROOT / cfg["best_model_dir"]).resolve()
    )
    checkpoints_dir = output_root / "checkpoints"

    # Strict baseline protection check before creating or writing any folder
    assert_writable_checkpoint_dir(output_root)
    assert_writable_checkpoint_dir(best_model_dir)
    assert_writable_checkpoint_dir(checkpoints_dir)

    training_cfg = dict(cfg["training"])
    adjustments: List[Dict[str, str]] = []
    if epochs_override is not None:
        adjustments.append(
            {
                "parameter": "num_train_epochs",
                "requested": str(training_cfg["num_train_epochs"]),
                "actual": str(epochs_override),
                "reason": "Explicit CLI/test epochs_override supplied.",
            }
        )
        training_cfg["num_train_epochs"] = int(epochs_override)

    precision = _resolve_precision(
        requested_precision=str(training_cfg.get("precision", "fp16")),
        require_gpu=require_gpu,
        allow_cpu=allow_cpu,
    )
    if precision.adjustment is not None:
        adjustments.append(precision.adjustment)

    set_seed(int(training_cfg["seed"]))

    # Load strictly train + validation splits (NEVER test split)
    loader = dataset_loader or ComparisonDatasetLoader()
    train_records = loader.load_split("train")
    val_records = loader.load_split("validation")

    if max_train_samples is not None:
        adjustments.append(
            {
                "parameter": "max_train_samples",
                "requested": str(len(train_records)),
                "actual": str(min(len(train_records), max_train_samples)),
                "reason": "Explicit max_train_samples subset flag supplied.",
            }
        )
        train_records = train_records[:max_train_samples]
    if max_val_samples is not None:
        adjustments.append(
            {
                "parameter": "max_val_samples",
                "requested": str(len(val_records)),
                "actual": str(min(len(val_records), max_val_samples)),
                "reason": "Explicit max_val_samples subset flag supplied.",
            }
        )
        val_records = val_records[:max_val_samples]

    model_source = model_source_override or str(cfg["hf_model_id"])
    logger.info(
        "Starting Stage 3 training for '%s' (%s) | train=%d, val=%d | precision=%s",
        model_key,
        model_source,
        len(train_records),
        len(val_records),
        precision.actual_precision,
    )

    output_root.mkdir(parents=True, exist_ok=True)
    best_model_dir.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_source, local_files_only=local_files_only)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_source, local_files_only=local_files_only)

    # Disable KV caching during training to reduce activation memory and silence Seq2Seq warnings
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False

    max_input_length = int(training_cfg["max_input_length"])
    max_target_length = int(training_cfg["max_target_length"])
    train_ds = _tokenize_records(train_records, tokenizer, max_input_length, max_target_length)
    val_ds = _tokenize_records(val_records, tokenizer, max_input_length, max_target_length)

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model,
        label_pad_token_id=-100,
    )

    training_args = _build_training_arguments(
        checkpoints_dir=checkpoints_dir,
        training_cfg=training_cfg,
        precision=precision,
        total_train_rows=len(train_records),
    )

    early_stopping = EarlyStoppingCallback(
        early_stopping_patience=int(training_cfg.get("early_stopping_patience", 2)),
        early_stopping_threshold=float(training_cfg.get("early_stopping_threshold", 0.0)),
    )

    trainer_sig = inspect.signature(Seq2SeqTrainer.__init__).parameters
    trainer_kwargs: Dict[str, Any] = {
        "model": model,
        "args": training_args,
        "train_dataset": train_ds,
        "eval_dataset": val_ds,
        "data_collator": data_collator,
        "callbacks": [early_stopping],
    }
    if "processing_class" in trainer_sig:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = Seq2SeqTrainer(**trainer_kwargs)

    _collect_hardware_telemetry(reset_peak=True)
    started_at = datetime.now(timezone.utc).isoformat()
    wall_start = time.perf_counter()

    train_output = trainer.train()
    eval_metrics = trainer.evaluate()

    duration_seconds = round(time.perf_counter() - wall_start, 2)
    finished_at = datetime.now(timezone.utc).isoformat()
    hardware_after = _collect_hardware_telemetry(reset_peak=False)

    trainer.save_model(str(best_model_dir))
    tokenizer.save_pretrained(str(best_model_dir))
    trainer.state.save_to_json(str(best_model_dir / "trainer_state.json"))

    log_history = list(getattr(trainer.state, "log_history", []))
    history_payload = {
        "model_key": model_key,
        "best_metric": getattr(trainer.state, "best_metric", None),
        "best_model_checkpoint": getattr(trainer.state, "best_model_checkpoint", None),
        "global_step": getattr(trainer.state, "global_step", None),
        "epoch": getattr(trainer.state, "epoch", None),
        "final_eval_metrics": eval_metrics,
        "log_history": log_history,
    }
    history_path = output_root / "training_history.json"
    history_path.write_text(json.dumps(history_payload, indent=2), encoding="utf-8")

    metadata_payload: Dict[str, Any] = {
        "model_key": model_key,
        "display_name": cfg.get("display_name", spec.display_name),
        "hf_model_id": cfg["hf_model_id"],
        "model_source_loaded": model_source,
        "architecture": type(model).__name__,
        "total_params": sum(p.numel() for p in model.parameters()),
        "git_commit": _get_git_commit(),
        "started_at_utc": started_at,
        "finished_at_utc": finished_at,
        "training_duration_seconds": duration_seconds,
        "dataset": {
            "prepared_dir": str(loader.prepared_dir),
            "train_rows": len(train_records),
            "validation_rows": len(val_records),
            "test_split_used": False,
        },
        "requested_hyperparameters": cfg["training"],
        "actual_hyperparameters": {
            **training_cfg,
            "precision": precision.actual_precision,
            "fp16": precision.fp16,
            "bf16": precision.bf16,
        },
        "hyperparameter_adjustments": adjustments,
        "results": {
            "train_loss": getattr(train_output, "training_loss", None),
            "best_val_loss": getattr(trainer.state, "best_metric", None),
            "final_eval_loss": eval_metrics.get("eval_loss"),
            "epochs_completed": getattr(trainer.state, "epoch", None),
            "global_step": getattr(trainer.state, "global_step", None),
            "best_model_checkpoint": getattr(trainer.state, "best_model_checkpoint", None),
        },
        "hardware": hardware_after,
        "final_checkpoint_path": str(best_model_dir),
        "training_history_file": str(history_path),
    }

    for meta_target in (best_model_dir / "training_metadata.json", output_root / "training_metadata.json"):
        meta_target.write_text(json.dumps(metadata_payload, indent=2), encoding="utf-8")

    # Release trainer/model memory cleanly before sequential next run
    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return metadata_payload


def verify_checkpoint_smoke(
    model_key: str,
    checkpoint_dir: Optional[Path] = None,
    device: str = "cpu",
) -> Dict[str, Any]:
    """Loads a saved checkpoint strictly locally and runs one generation smoke test."""
    loaded = load_comparison_model(
        model_key_or_spec=model_key,
        checkpoint_dir=checkpoint_dir,
        device=device,
        local_files_only=True,
        allow_download=False,
        is_trainable=False,
    )
    sample_ctx = "Photosynthesis converts light energy into chemical energy inside plant chloroplasts."
    sample_ans = "chloroplasts"
    prompt = loaded.spec.format_prompt(sample_ctx, sample_ans)
    encoded = loaded.tokenizer(
        prompt,
        max_length=loaded.spec.decoding_settings.max_input_length,
        truncation=True,
        return_tensors="pt",
    ).to(loaded.device)
    with torch.inference_mode():
        output_ids = loaded.model.generate(
            **encoded,
            max_new_tokens=loaded.spec.decoding_settings.max_new_tokens,
            min_new_tokens=1,
            num_beams=loaded.spec.decoding_settings.num_beams,
            early_stopping=True,
        )
    generated = loaded.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
    return {
        "model_key": model_key,
        "checkpoint_dir": str(loaded.checkpoint_dir),
        "architecture": loaded.metadata["architecture"],
        "total_params": loaded.metadata["total_params"],
        "prompt": prompt,
        "generated_question": generated,
        "smoke_passed": bool(generated),
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="QuizGen AI Stage 3 Seq2Seq Model Training")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["t5_base", "flan_t5_base", "bart_base"],
        choices=["t5_base", "flan_t5_base", "bart_base"],
        help="Candidate models to fine-tune sequentially.",
    )
    parser.add_argument(
        "--allow-cpu",
        action="store_true",
        help="Allow CPU fallback for synthetic tests (NOT recommended for full 10k-row training).",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Require HF model weights to already exist locally without downloading.",
    )
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-val-samples", type=int, default=None)
    parser.add_argument("--epochs-override", type=int, default=None)
    parser.add_argument("--skip-smoke", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    summaries: List[Dict[str, Any]] = []
    for model_key in args.models:
        config_file = EXPERIMENTS_CONFIG_DIR / f"{model_key}.yaml"
        meta = train_single_model(
            config_path=config_file,
            require_gpu=not args.allow_cpu,
            allow_cpu=args.allow_cpu,
            local_files_only=args.local_files_only,
            max_train_samples=args.max_train_samples,
            max_val_samples=args.max_val_samples,
            epochs_override=args.epochs_override,
        )
        entry: Dict[str, Any] = {"training": meta}
        if not args.skip_smoke:
            entry["smoke_test"] = verify_checkpoint_smoke(
                model_key=model_key,
                checkpoint_dir=Path(meta["final_checkpoint_path"]),
            )
        summaries.append(entry)

    print(json.dumps({"stage3_runs": summaries}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
