"""Unit tests for Model Loader and Checkpointing module."""

from pathlib import Path
import pytest
import torch
from transformers import T5ForConditionalGeneration

from src.config import DEFAULT_BASE_MODEL, FINETUNED_QG_MODEL_DIR
from src.question_generation.model_loader import (
    get_device,
    load_qg_model,
    save_qg_model,
)


def test_get_device():
    """Verifies device detection returns a valid torch.device."""
    dev = get_device()
    assert isinstance(dev, torch.device)
    assert dev.type in ("cuda", "cpu")

    explicit_cpu = get_device("cpu")
    assert explicit_cpu.type == "cpu"


def test_model_loading_and_architecture():
    """Verifies loading base T5 model and tokenizer architecture."""
    model, tokenizer = load_qg_model(model_name_or_path=DEFAULT_BASE_MODEL, device="cpu", is_trainable=False, local_files_only=True)
    assert isinstance(model, T5ForConditionalGeneration)
    assert len(tokenizer) == 32100

    total_params = sum(p.numel() for p in model.parameters())
    assert total_params > 50_000_000  # T5-small ~60.5M params


def test_finetuned_best_model_loads_strictly_locally():
    """Verifies Kaggle fine-tuned best_model loads with AutoModelForSeq2SeqLM without downloading."""
    if not FINETUNED_QG_MODEL_DIR.exists():
        pytest.skip("Fine-tuned best_model directory not present.")
    for required_file in ("config.json", "model.safetensors", "tokenizer.json", "tokenizer_config.json"):
        assert (FINETUNED_QG_MODEL_DIR / required_file).exists(), f"Missing {required_file}"

    model, tokenizer = load_qg_model(
        model_name_or_path=FINETUNED_QG_MODEL_DIR,
        device="cpu",
        is_trainable=False,
        local_files_only=True,
    )
    assert isinstance(model, T5ForConditionalGeneration)
    assert len(tokenizer) == 32100


def test_save_and_reload_model(tmp_path):
    """Verifies checkpoint saving and reloading."""
    model, tokenizer = load_qg_model(device="cpu", is_trainable=False)
    save_dir = tmp_path / "test_checkpoint"

    saved_path = save_qg_model(
        model=model,
        tokenizer=tokenizer,
        output_dir=save_dir,
        metrics={"eval_loss": 1.85},
    )
    assert saved_path.exists()
    assert (save_dir / "config.json").exists()
    assert (save_dir / "model_metadata.json").exists()

    # Reload from saved checkpoint
    reloaded_model, reloaded_tok = load_qg_model(
        model_name_or_path=save_dir,
        device="cpu",
        is_trainable=False,
    )
    assert isinstance(reloaded_model, T5ForConditionalGeneration)
    assert len(reloaded_tok) == len(tokenizer)

