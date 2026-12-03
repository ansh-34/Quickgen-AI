"""Unit tests for Phase 4 Stage 1 comparative evaluation modules."""

from types import SimpleNamespace
import json
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from src.config import FINETUNED_QG_MODEL_DIR
from src.model_comparison import (
    ComparisonDatasetLoader,
    assert_writable_checkpoint_dir,
    get_comparison_manifest,
    get_model_spec,
    inspect_baseline_provenance,
    list_model_specs,
    load_comparison_model,
)


class _DummyConfig:
    model_type = "bart"
    decoder_start_token_id = 2


class BartForConditionalGeneration(torch.nn.Module):
    """Minimal dummy BART module with BART special-token config for loader tests."""

    def __init__(self) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(4, 4)
        self.config = _DummyConfig()


class _DummyBartTokenizer:
    pad_token_id = 1
    eos_token_id = 2
    bos_token_id = 0

    def __len__(self) -> int:
        return 50265


def test_model_registry_and_separate_paths():
    """Verifies all four compared models share contract settings and distinct output paths."""
    specs = list_model_specs(include_baseline=True)
    assert [s.key for s in specs] == ["t5_small", "t5_base", "flan_t5_base", "bart_base"]

    # Aliases resolve cleanly
    assert get_model_spec("t5-small").key == "t5_small"
    assert get_model_spec("flan-t5-base").key == "flan_t5_base"

    checkpoint_dirs = {s.checkpoint_dir.resolve() for s in specs}
    assert len(checkpoint_dirs) == 4  # Every model has its own isolated checkpoint dir

    baseline = get_model_spec("t5_small")
    assert baseline.is_baseline_readonly is True
    assert baseline.checkpoint_dir.resolve() == FINETUNED_QG_MODEL_DIR.resolve()

    trainable_specs = list_model_specs(include_baseline=False)
    assert len(trainable_specs) == 3
    assert all(not s.is_baseline_readonly for s in trainable_specs)

    # Identical shared prompt & decoding settings across all 4 models
    prompt_templates = {s.prompt_template for s in specs}
    decoding_dicts = {json.dumps(s.decoding_settings.to_dict(), sort_keys=True) for s in specs}
    assert prompt_templates == {"generate question: context: {context} answer: {answer}"}
    assert len(decoding_dicts) == 1

    manifest = get_comparison_manifest()
    assert set(manifest["models"].keys()) == {"t5_small", "t5_base", "flan_t5_base", "bart_base"}
    for key, entry in manifest["models"].items():
        assert entry["config_difference_note"], f"Missing config_difference_note for {key}"


def test_baseline_write_protection():
    """Prevents any training/export code from modifying the frozen T5-small baseline directory."""
    with pytest.raises(PermissionError):
        assert_writable_checkpoint_dir(FINETUNED_QG_MODEL_DIR)

    with pytest.raises(PermissionError):
        assert_writable_checkpoint_dir(FINETUNED_QG_MODEL_DIR.parent)

    with pytest.raises(PermissionError):
        assert_writable_checkpoint_dir(FINETUNED_QG_MODEL_DIR / "subcheck")

    for trainable_key in ("t5_base", "flan_t5_base", "bart_base"):
        spec = get_model_spec(trainable_key)
        resolved = assert_writable_checkpoint_dir(spec.checkpoint_dir)
        assert resolved == spec.checkpoint_dir.resolve()


def test_prepared_dataset_loader_read_only_and_integrity():
    """Audits real prepared SciQ splits strictly read-only without mutating files."""
    loader = ComparisonDatasetLoader()
    report = loader.validate_split_integrity()

    assert report.is_schema_valid is True
    assert report.has_missing_values is False
    assert report.has_cross_split_triplet_overlap is False

    assert report.split_stats["train"].num_rows == 10480
    assert report.split_stats["validation"].num_rows == 887
    assert report.split_stats["test"].num_rows == 884
    assert all(st.prompt_format_mismatches == 0 for st in report.split_stats.values())

    test_a = loader.get_test_pairs(limit=15)
    test_b = loader.get_test_pairs(limit=15)
    assert len(test_a) == 15
    assert [r.source_text for r in test_a] == [r.source_text for r in test_b]

    alignment = loader.audit_baseline_dataset_alignment()
    assert alignment["splits"]["validation"]["shared_triplets"] == 887
    assert alignment["splits"]["test"]["shared_triplets"] == 884
    assert alignment["splits"]["train"]["csv_subset_of_prepared"] is True


def test_synthetic_duplicate_and_leakage_detection(tmp_path: Path):
    """Detects intra-split duplicates and cross-split triplet leakage cleanly."""
    spec = get_model_spec("t5_small")

    def _row(split: str, ctx: str, ans: str, q: str):
        return {
            "source_text": spec.format_prompt(ctx, ans),
            "target_text": q,
            "context": ctx,
            "answer": ans,
            "question": q,
            "split": split,
        }

    train_rows = [
        _row("train", "Mitochondria make ATP in eukaryotic cells.", "ATP", "What molecule do mitochondria produce?"),
        _row("train", "Mitochondria make ATP in eukaryotic cells.", "ATP", "What molecule do mitochondria produce?"),
    ]
    val_rows = [
        _row("validation", "Chloroplasts absorb sunlight during photosynthesis.", "sunlight", "What do chloroplasts absorb?"),
    ]
    test_rows = [
        _row("test", "Mitochondria make ATP in eukaryotic cells.", "ATP", "What molecule do mitochondria produce?"),
    ]

    for name, rows in (("train", train_rows), ("validation", val_rows), ("test", test_rows)):
        (tmp_path / f"{name}_prepared.json").write_text(json.dumps(rows), encoding="utf-8")

    loader = ComparisonDatasetLoader(prepared_dir=tmp_path)
    report = loader.validate_split_integrity()

    assert report.split_stats["train"].duplicate_triplets == 1
    assert report.has_cross_split_triplet_overlap is True
    train_test = next(o for o in report.cross_split_overlaps if o.split_a == "train" and o.split_b == "test")
    assert train_test.exact_triplet_overlap == 1


def test_baseline_t5_small_loads_strictly_offline_and_provenance():
    """Verifies T5-small baseline loads strictly from local files and reports provenance gap honestly."""
    provenance = inspect_baseline_provenance()
    assert provenance["exists"] is True
    assert provenance["provenance_verified_exact"] is False
    assert provenance["training_args_summary"]["num_train_epochs"] == 4
    assert provenance["training_args_summary"]["learning_rate"] == pytest.approx(3e-4)

    loaded = load_comparison_model("t5_small", device="cpu", local_files_only=True)
    assert loaded.metadata["architecture"] == "T5ForConditionalGeneration"
    assert loaded.metadata["total_params"] == 60_506_624
    assert loaded.metadata["is_baseline_readonly"] is True
    assert loaded.metadata["special_tokens"]["pad_token_id"] == 0
    assert loaded.metadata["special_tokens"]["eos_token_id"] == 1
    assert all(not p.requires_grad for p in loaded.model.parameters())


def test_missing_checkpoint_blocks_silent_download(tmp_path: Path):
    """Ensures evaluating an untrained model raises FileNotFoundError instead of hub download."""
    missing_dir = tmp_path / "t5_base_missing"
    with pytest.raises(FileNotFoundError, match="offline-first policy"):
        load_comparison_model("t5_base", checkpoint_dir=missing_dir, device="cpu", local_files_only=True)


def test_bart_architecture_agnostic_loading_mocked(tmp_path: Path):
    """Verifies loader handles BART Byte-Level BPE special tokens without T5 assumptions."""
    ckpt_dir = tmp_path / "bart_best"
    ckpt_dir.mkdir(parents=True)
    (ckpt_dir / "config.json").write_text("{}", encoding="utf-8")
    (ckpt_dir / "model.safetensors").write_bytes(b"stub")
    (ckpt_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (ckpt_dir / "training_metadata.json").write_text(
        json.dumps({"dataset_split": "prepared_sciq", "epochs": 4}),
        encoding="utf-8",
    )

    dummy_model = BartForConditionalGeneration()
    dummy_tokenizer = _DummyBartTokenizer()

    with (
        patch("src.model_comparison.model_loader.AutoTokenizer.from_pretrained", return_value=dummy_tokenizer) as tok_mock,
        patch("src.model_comparison.model_loader.AutoModelForSeq2SeqLM.from_pretrained", return_value=dummy_model) as mdl_mock,
    ):
        loaded = load_comparison_model("bart_base", checkpoint_dir=ckpt_dir, device="cpu", local_files_only=True)

    tok_mock.assert_called_once_with(str(ckpt_dir.resolve()), local_files_only=True)
    mdl_mock.assert_called_once_with(str(ckpt_dir.resolve()), local_files_only=True)
    assert loaded.metadata["architecture"] == "BartForConditionalGeneration"
    assert loaded.metadata["special_tokens"]["pad_token_id"] == 1
    assert loaded.metadata["special_tokens"]["eos_token_id"] == 2
    assert loaded.metadata["special_tokens"]["bos_token_id"] == 0
    assert loaded.metadata["special_tokens"]["decoder_start_token_id"] == 2
    assert loaded.metadata["training_metadata"]["epochs"] == 4
