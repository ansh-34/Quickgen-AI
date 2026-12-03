"""Model Loader Module for T5 Question Generation (Phase 2).

Manages model loading, device placement, configuration, and persistence:
- Supports base models: google-t5/t5-small, t5-small, google/flan-t5-small
- Automatically detects GPU (CUDA) when available, falling back safely to CPU
- Loads both base pretrained weights and saved fine-tuned checkpoints
- Saves fine-tuned model checkpoints along with tokenizer and training metadata
- Configurable architecture inspection and parameter count reporting
"""

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union
import json
import torch
from transformers import (
    AutoConfig,
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizer,
    PreTrainedTokenizerFast,
    T5ForConditionalGeneration,
)

from src.config import (
    ACTIVE_QG_MODEL_DIR,
    DEFAULT_BASE_MODEL,
    FALLBACK_BASE_MODEL,
    QUESTION_GEN_MODEL_DIR,
    get_logger,
)

logger = get_logger("ModelLoader")


def get_device(requested_device: Optional[str] = None) -> torch.device:
    """Detects and returns the optimal available PyTorch device.

    Args:
        requested_device: Optional explicit device string ('cuda', 'cpu', 'cuda:0').

    Returns:
        torch.device instance.
    """
    if requested_device is not None:
        device = torch.device(requested_device)
        logger.info("Using user-requested device: %s", device)
        return device

    if torch.cuda.is_available():
        device = torch.device("cuda")
        gpu_name = torch.cuda.get_device_name(0)
        gpu_mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        logger.info("CUDA GPU detected: %s (%.2f GB VRAM). Using GPU.", gpu_name, gpu_mem)
    else:
        device = torch.device("cpu")
        logger.info("CUDA not available. Using CPU for execution.")

    return device


def load_qg_model(
    model_name_or_path: Union[str, Path] = ACTIVE_QG_MODEL_DIR,
    device: Optional[Union[str, torch.device]] = None,
    torch_dtype: Optional[torch.dtype] = None,
    is_trainable: bool = False,
    local_files_only: Optional[bool] = None,
) -> Tuple[PreTrainedModel, Union[PreTrainedTokenizer, PreTrainedTokenizerFast]]:
    """Loads a T5/Seq2Seq conditional generation model and its tokenizer.

    When `model_name_or_path` points to a local directory checkpoint, loads strictly
    from that directory with `local_files_only=True` and never silently falls back to
    downloading pretrained base weights.
    """
    target_device = get_device(str(device) if device is not None else None)
    model_str = str(model_name_or_path)
    is_local_checkpoint = Path(model_str).exists()
    logger.info("Loading Question Generation model and tokenizer from: %s", model_str)

    if is_local_checkpoint:
        tokenizer = AutoTokenizer.from_pretrained(model_str, local_files_only=True)
        model = AutoModelForSeq2SeqLM.from_pretrained(
            model_str,
            torch_dtype=torch_dtype,
            local_files_only=True,
        )
        logger.info("Loaded fine-tuned checkpoint strictly from local path: %s", model_str)
    else:
        # Hub identifier mode
        candidate_ids = [model_str]
        if model_str in (DEFAULT_BASE_MODEL, FALLBACK_BASE_MODEL):
            candidate_ids = [model_str, DEFAULT_BASE_MODEL, FALLBACK_BASE_MODEL]

        tokenizer = None
        tokenizer_errors = []
        for try_path in candidate_ids:
            try:
                tokenizer = AutoTokenizer.from_pretrained(try_path, local_files_only=True)
                break
            except Exception as e:
                tokenizer_errors.append(e)
                if local_files_only is True:
                    continue
                try:
                    tokenizer = AutoTokenizer.from_pretrained(try_path)
                    break
                except Exception as e2:
                    tokenizer_errors.append(e2)

        if tokenizer is None:
            raise RuntimeError(
                f"Failed to load tokenizer for '{model_str}'. Errors: {tokenizer_errors}"
            )

        model = None
        model_errors = []
        for try_path in candidate_ids:
            try:
                model = AutoModelForSeq2SeqLM.from_pretrained(
                    try_path,
                    torch_dtype=torch_dtype,
                    local_files_only=True,
                )
                logger.info("Loaded model weights from local cache: %s", try_path)
                break
            except Exception as e:
                model_errors.append(e)
                if local_files_only is True:
                    continue
                try:
                    model = AutoModelForSeq2SeqLM.from_pretrained(
                        try_path,
                        torch_dtype=torch_dtype,
                    )
                    logger.info("Loaded model weights remotely: %s", try_path)
                    break
                except Exception as e2:
                    model_errors.append(e2)

        if model is None:
            raise RuntimeError(
                f"Failed to load model weights for '{model_str}'. Errors: {model_errors}"
            )

    model.to(target_device)

    if is_trainable:
        model.train()
    else:
        model.eval()

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info(
        "Model successfully initialized on %s: %s total parameters (%s trainable).",
        target_device,
        f"{total_params:,}",
        f"{trainable_params:,}",
    )

    return model, tokenizer


def save_qg_model(
    model: PreTrainedModel,
    tokenizer: Union[PreTrainedTokenizer, PreTrainedTokenizerFast],
    output_dir: Union[str, Path] = QUESTION_GEN_MODEL_DIR,
    metrics: Optional[Dict[str, Any]] = None,
    extra_config: Optional[Dict[str, Any]] = None,
) -> Path:
    """Saves a fine-tuned model checkpoint, tokenizer, and metadata.

    Args:
        model: Fine-tuned PyTorch model.
        tokenizer: Associated tokenizer.
        output_dir: Target directory path for saving.
        metrics: Optional dictionary of evaluation/training metrics.
        extra_config: Optional extra configuration metadata.

    Returns:
        Path to the saved model directory.
    """
    save_path = Path(output_dir).resolve()
    save_path.mkdir(parents=True, exist_ok=True)
    logger.info("Saving model and tokenizer checkpoint to: %s", save_path)

    # Save model weights and configuration
    model.save_pretrained(save_path)
    # Save tokenizer files
    tokenizer.save_pretrained(save_path)

    # Save training and model metadata
    metadata = {
        "model_architecture": model.__class__.__name__,
        "base_model": getattr(model.config, "_name_or_path", "unknown"),
        "vocab_size": getattr(model.config, "vocab_size", len(tokenizer)),
        "metrics": metrics or {},
        "extra_config": extra_config or {},
    }
    metadata_path = save_path / "model_metadata.json"
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    logger.info("Successfully persisted model checkpoint and metadata to: %s", save_path)
    return save_path

