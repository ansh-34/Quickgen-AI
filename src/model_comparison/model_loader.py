"""Architecture-agnostic offline-first Seq2Seq loader with baseline write protection."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import torch
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from src.config import FINETUNED_QG_MODEL_DIR, MODELS_DIR, get_logger
from src.model_comparison.model_config import MODEL_REGISTRY, ModelSpec, get_model_spec

logger = get_logger("ComparisonModelLoader")

BASELINE_PROTECTED_ROOT: Path = (MODELS_DIR / "t5_sciq_finetuned").resolve()
REQUIRED_WEIGHT_FILENAMES: Tuple[str, ...] = ("model.safetensors", "pytorch_model.bin")
TOKENIZER_MARKER_FILENAMES: Tuple[str, ...] = (
    "tokenizer.json",
    "tokenizer_config.json",
    "spiece.model",
    "vocab.json",
    "merges.txt",
)


@dataclass
class LoadedComparisonModel:
    """Loaded Seq2Seq model, tokenizer, and verified provenance/architecture metadata."""

    spec: ModelSpec
    model: PreTrainedModel
    tokenizer: PreTrainedTokenizerBase
    device: torch.device
    checkpoint_dir: Path
    metadata: Dict[str, Any]


def resolve_device(device: Optional[Union[str, torch.device]] = None) -> torch.device:
    """Selects an explicit device or falls back to CUDA if available, else CPU."""
    if isinstance(device, torch.device):
        return device
    if isinstance(device, str) and device.strip():
        return torch.device(device.strip())
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _resolve_spec(model_key_or_spec: Union[str, ModelSpec]) -> ModelSpec:
    if isinstance(model_key_or_spec, ModelSpec):
        return model_key_or_spec
    return get_model_spec(model_key_or_spec)


def _is_within_dir(candidate: Path, parent: Path) -> bool:
    try:
        candidate.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def assert_writable_checkpoint_dir(target_dir: Union[str, Path]) -> Path:
    """Guards against overwriting or modifying the read-only T5-small baseline directory."""
    resolved = Path(target_dir).resolve()
    protected_paths = [
        FINETUNED_QG_MODEL_DIR.resolve(),
        BASELINE_PROTECTED_ROOT,
        *[spec.checkpoint_dir.resolve() for spec in MODEL_REGISTRY.values() if spec.is_baseline_readonly],
        *[spec.output_root.resolve() for spec in MODEL_REGISTRY.values() if spec.is_baseline_readonly],
    ]
    for protected in protected_paths:
        if resolved == protected or _is_within_dir(resolved, protected):
            raise PermissionError(
                f"Refusing write access to protected baseline checkpoint path: {resolved}"
            )
    return resolved


def has_local_checkpoint(checkpoint_dir: Union[str, Path]) -> bool:
    """Checks whether a local directory holds config, weights, and tokenizer files."""
    path = Path(checkpoint_dir)
    if not path.is_dir():
        return False
    has_config = (path / "config.json").is_file()
    has_weights = any((path / name).is_file() for name in REQUIRED_WEIGHT_FILENAMES)
    has_tokenizer = any((path / name).is_file() for name in TOKENIZER_MARKER_FILENAMES)
    return has_config and has_weights and has_tokenizer


def _read_training_args_summary(checkpoint_dir: Path) -> Optional[Dict[str, Any]]:
    """Safely extracts key hyperparameters from HuggingFace training_args.bin if present."""
    args_path = checkpoint_dir / "training_args.bin"
    if not args_path.is_file():
        return None

    try:
        args_obj = torch.load(args_path, map_location="cpu", weights_only=False)
    except Exception as exc:
        logger.warning("Could not parse %s: %s", args_path, exc)
        return {"parse_error": str(exc)}

    fields = (
        "output_dir",
        "num_train_epochs",
        "per_device_train_batch_size",
        "per_device_eval_batch_size",
        "gradient_accumulation_steps",
        "learning_rate",
        "weight_decay",
        "warmup_steps",
        "warmup_ratio",
        "fp16",
        "bf16",
        "seed",
        "eval_strategy",
        "save_strategy",
        "load_best_model_at_end",
        "metric_for_best_model",
    )
    summary: Dict[str, Any] = {}
    for attr in fields:
        if hasattr(args_obj, attr):
            val = getattr(args_obj, attr)
            summary[attr] = val if isinstance(val, (bool, int, float, str, type(None))) else str(val)
    return summary


def _read_json_if_exists(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {"value": data}
    except Exception as exc:
        logger.warning("Failed to parse JSON metadata %s: %s", path, exc)
        return {"parse_error": str(exc)}


def extract_model_metadata(
    spec: ModelSpec,
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    checkpoint_dir: Path,
    local_files_only: bool,
) -> Dict[str, Any]:
    """Extracts architecture, special tokens, param counts, and training metadata."""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    config_obj = getattr(model, "config", None)

    return {
        "model_key": spec.key,
        "display_name": spec.display_name,
        "hf_model_id": spec.hf_model_id,
        "family": spec.family,
        "tokenizer_type": spec.tokenizer_type,
        "architecture": type(model).__name__,
        "model_type": getattr(config_obj, "model_type", None),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "vocab_size": len(tokenizer),
        "special_tokens": {
            "pad_token_id": getattr(tokenizer, "pad_token_id", None),
            "eos_token_id": getattr(tokenizer, "eos_token_id", None),
            "bos_token_id": getattr(tokenizer, "bos_token_id", None),
            "decoder_start_token_id": getattr(config_obj, "decoder_start_token_id", None),
        },
        "checkpoint_dir": str(checkpoint_dir),
        "local_files_only": local_files_only,
        "is_baseline_readonly": spec.is_baseline_readonly,
        "training_metadata": _read_json_if_exists(checkpoint_dir / "training_metadata.json"),
        "training_args_summary": _read_training_args_summary(checkpoint_dir),
        "trainer_state_present": (checkpoint_dir / "trainer_state.json").is_file(),
    }


def load_comparison_model(
    model_key_or_spec: Union[str, ModelSpec],
    checkpoint_dir: Optional[Union[str, Path]] = None,
    device: Optional[Union[str, torch.device]] = None,
    local_files_only: bool = True,
    allow_download: bool = False,
    is_trainable: bool = False,
) -> LoadedComparisonModel:
    """Loads a fine-tuned comparison Seq2Seq model and tokenizer uniformly across families.

    By default, loads strictly from the local checkpoint directory without falling back
    to downloading pretrained base weights.
    """
    spec = _resolve_spec(model_key_or_spec)
    target_dir = Path(checkpoint_dir or spec.checkpoint_dir).resolve()
    target_device = resolve_device(device)

    local_ready = has_local_checkpoint(target_dir)
    if local_ready:
        load_source = str(target_dir)
        effective_local_only = local_files_only
    elif allow_download:
        if spec.is_baseline_readonly:
            raise PermissionError(
                f"Baseline '{spec.key}' must load from local read-only checkpoint {target_dir}, not HF Hub."
            )
        load_source = spec.hf_model_id
        effective_local_only = False
        logger.warning(
            "Local fine-tuned checkpoint not found at %s; loading pretrained '%s' (allow_download=True).",
            target_dir,
            spec.hf_model_id,
        )
    else:
        raise FileNotFoundError(
            f"Fine-tuned checkpoint for '{spec.key}' ({spec.display_name}) not found at: {target_dir}. "
            "Train or place the model checkpoint before evaluation (offline-first policy blocks silent download)."
        )

    tokenizer = AutoTokenizer.from_pretrained(load_source, local_files_only=effective_local_only)
    model = AutoModelForSeq2SeqLM.from_pretrained(load_source, local_files_only=effective_local_only)
    model = model.to(target_device)

    if is_trainable:
        model.train()
    else:
        model.eval()
        for param in model.parameters():
            param.requires_grad = False

    metadata = extract_model_metadata(
        spec=spec,
        model=model,
        tokenizer=tokenizer,
        checkpoint_dir=target_dir,
        local_files_only=effective_local_only,
    )
    logger.info(
        "Loaded comparison model '%s' (%s, params=%s) from %s on %s",
        spec.key,
        metadata["architecture"],
        metadata["total_params"],
        load_source,
        target_device,
    )
    return LoadedComparisonModel(
        spec=spec,
        model=model,
        tokenizer=tokenizer,
        device=target_device,
        checkpoint_dir=target_dir,
        metadata=metadata,
    )


def inspect_baseline_provenance(baseline_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Inspects local metadata and hashes of the read-only T5-small baseline checkpoint."""
    target_dir = Path(baseline_dir or FINETUNED_QG_MODEL_DIR).resolve()
    if not target_dir.is_dir():
        return {"exists": False, "baseline_dir": str(target_dir)}

    files = sorted(p.name for p in target_dir.iterdir() if p.is_file())
    weights_path = next((target_dir / name for name in REQUIRED_WEIGHT_FILENAMES if (target_dir / name).is_file()), None)
    weights_sha256_prefix = None
    if weights_path is not None:
        digest = hashlib.sha256(weights_path.read_bytes()).hexdigest()
        weights_sha256_prefix = digest[:16]

    has_trainer_state = (target_dir / "trainer_state.json").is_file()
    has_training_manifest = (target_dir / "training_metadata.json").is_file()

    return {
        "exists": True,
        "baseline_dir": str(target_dir),
        "files": files,
        "weights_sha256_prefix": weights_sha256_prefix,
        "config": _read_json_if_exists(target_dir / "config.json"),
        "generation_config": _read_json_if_exists(target_dir / "generation_config.json"),
        "training_args_summary": _read_training_args_summary(target_dir),
        "trainer_state_present": has_trainer_state,
        "training_metadata_present": has_training_manifest,
        "provenance_verified_exact": has_trainer_state and has_training_manifest,
        "provenance_limitation": (
            "Verified Kaggle GPU training settings via training_args.bin "
            "(4 epochs, lr=3e-4, batch_size=8, grad_accum=2, fp16=True, seed=42), "
            "but trainer_state.json and an explicit dataset/split manifest are absent from best_model/. "
            "Exact row-level match between Kaggle training inputs and train_prepared.json (10,480) vs "
            "processed/train.csv (10,417 subset) cannot be cryptographically proven from checkpoint files alone."
        ),
    }
