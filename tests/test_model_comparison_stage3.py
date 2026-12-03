"""Unit and synthetic verification tests for Stage 3 training infrastructure."""

import json
from pathlib import Path

import pytest
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
import torch
from transformers import (
    AutoTokenizer,
    BartConfig,
    BartForConditionalGeneration,
    PreTrainedTokenizerFast,
    T5Config,
    T5ForConditionalGeneration,
)

from experiments.training.train_seq2seq import (
    load_training_yaml,
    train_single_model,
    verify_checkpoint_smoke,
)
from src.config import FINETUNED_QG_MODEL_DIR
from src.model_comparison.dataset_loader import ComparisonDatasetLoader
from src.model_comparison.model_config import EXPERIMENTS_CONFIG_DIR, get_model_spec


def _create_synthetic_train_val_dir(target_dir: Path) -> Path:
    """Creates tiny prepared train/validation splits WITHOUT test_prepared.json."""
    target_dir.mkdir(parents=True, exist_ok=True)
    spec = get_model_spec("t5_base")

    def _rows(split: str, count: int):
        items = []
        for idx in range(count):
            ctx = f"Mitochondria generate chemical energy ATP inside cell number {idx}."
            ans = "ATP"
            q = "What energy molecule do mitochondria generate?"
            items.append(
                {
                    "source_text": spec.format_prompt(ctx, ans),
                    "target_text": q,
                    "context": ctx,
                    "answer": ans,
                    "question": q,
                    "split": split,
                }
            )
        return items

    (target_dir / "train_prepared.json").write_text(json.dumps(_rows("train", 8)), encoding="utf-8")
    (target_dir / "validation_prepared.json").write_text(json.dumps(_rows("validation", 4)), encoding="utf-8")
    return target_dir


def test_stage3_yaml_configs_match_approved_hyperparameters():
    """Verifies YAML training configs match MODEL_REGISTRY and isolate test/baseline."""
    for key in ("t5_base", "flan_t5_base", "bart_base"):
        cfg_path = EXPERIMENTS_CONFIG_DIR / f"{key}.yaml"
        cfg = load_training_yaml(cfg_path)
        spec = get_model_spec(key)

        assert cfg["model_key"] == key
        assert cfg["hf_model_id"] == spec.hf_model_id
        assert cfg["dataset"]["train_split"] == "train"
        assert cfg["dataset"]["validation_split"] == "validation"
        assert "test_split" not in cfg["dataset"]

        tc = cfg["training"]
        assert float(tc["learning_rate"]) == pytest.approx(spec.training_config.learning_rate)
        assert int(tc["num_train_epochs"]) == spec.training_config.num_train_epochs
        assert int(tc["per_device_train_batch_size"]) == spec.training_config.per_device_train_batch_size
        assert int(tc["gradient_accumulation_steps"]) == spec.training_config.gradient_accumulation_steps
        assert float(tc["warmup_ratio"]) == pytest.approx(spec.training_config.warmup_ratio)
        assert str(tc["precision"]) == spec.training_config.precision
        assert int(tc["seed"]) == spec.training_config.seed
        assert int(tc["early_stopping_patience"]) >= 1
        assert tc["metric_for_best_model"] == "eval_loss"


def test_stage3_blocks_baseline_overwrite_and_requires_gpu_by_default(tmp_path: Path):
    """Enforces baseline write protection and refuses silent CPU training by default."""
    with pytest.raises(PermissionError, match="protected baseline"):
        train_single_model(
            config_path=EXPERIMENTS_CONFIG_DIR / "t5_base.yaml",
            output_root_override=FINETUNED_QG_MODEL_DIR.parent,
            best_model_dir_override=FINETUNED_QG_MODEL_DIR,
            require_gpu=False,
            allow_cpu=True,
        )

    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA GPU is not available"):
            train_single_model(
                config_path=EXPERIMENTS_CONFIG_DIR / "t5_base.yaml",
                output_root_override=tmp_path / "out",
                best_model_dir_override=tmp_path / "best",
                require_gpu=True,
                allow_cpu=False,
            )


def test_stage3_tiny_t5_training_early_stopping_metadata_and_smoke(tmp_path: Path):
    """Runs offline 2-epoch synthetic T5 training proving Trainer, metadata, and smoke inference work."""
    data_dir = _create_synthetic_train_val_dir(tmp_path / "data")
    tiny_src = tmp_path / "tiny_t5_init"
    tiny_src.mkdir(parents=True)

    tok = AutoTokenizer.from_pretrained(str(FINETUNED_QG_MODEL_DIR), local_files_only=True)
    tok.save_pretrained(str(tiny_src))

    tiny_cfg = T5Config(
        vocab_size=len(tok),
        d_model=32,
        d_kv=8,
        d_ff=64,
        num_layers=1,
        num_heads=4,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
        decoder_start_token_id=tok.pad_token_id,
    )
    tiny_model = T5ForConditionalGeneration(tiny_cfg)
    tiny_model.save_pretrained(str(tiny_src))

    out_root = tmp_path / "models_t5_base_sciq"
    best_dir = out_root / "best_model"

    metadata = train_single_model(
        config_path=EXPERIMENTS_CONFIG_DIR / "t5_base.yaml",
        output_root_override=out_root,
        best_model_dir_override=best_dir,
        model_source_override=str(tiny_src),
        dataset_loader=ComparisonDatasetLoader(prepared_dir=data_dir),
        require_gpu=False,
        allow_cpu=True,
        local_files_only=True,
        epochs_override=2,
    )

    assert metadata["model_key"] == "t5_base"
    assert metadata["dataset"]["train_rows"] == 8
    assert metadata["dataset"]["validation_rows"] == 4
    assert metadata["dataset"]["test_split_used"] is False
    assert metadata["results"]["best_val_loss"] is not None
    assert metadata["results"]["train_loss"] is not None
    assert metadata["training_duration_seconds"] >= 0.0
    assert any(adj["parameter"] == "precision" and adj["actual"] == "fp32" for adj in metadata["hyperparameter_adjustments"])

    for fname in ("config.json", "model.safetensors", "trainer_state.json", "training_metadata.json"):
        assert (best_dir / fname).is_file()
    assert (out_root / "training_history.json").is_file()

    smoke = verify_checkpoint_smoke("t5_base", checkpoint_dir=best_dir, device="cpu")
    assert smoke["architecture"] == "T5ForConditionalGeneration"
    assert smoke["smoke_passed"] is True


def test_stage3_tiny_bart_training_and_smoke(tmp_path: Path):
    """Runs offline 1-epoch synthetic BART training proving Byte-Level BPE + DataCollatorForSeq2Seq work."""
    data_dir = _create_synthetic_train_val_dir(tmp_path / "data_bart")
    tiny_bart_src = tmp_path / "tiny_bart_init"
    tiny_bart_src.mkdir(parents=True)

    vocab = {
        "<s>": 0,
        "<pad>": 1,
        "</s>": 2,
        "<unk>": 3,
        "generate": 4,
        "question:": 5,
        "context:": 6,
        "answer:": 7,
        "Mitochondria": 8,
        "chemical": 9,
        "energy": 10,
        "ATP": 11,
        "What": 12,
        "molecule": 13,
        "do": 14,
        "mitochondria": 15,
        "generate?": 16,
    }
    tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
    tok_backend.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        bos_token="<s>",
        pad_token="<pad>",
        eos_token="</s>",
        unk_token="<unk>",
    )
    tok.save_pretrained(str(tiny_bart_src))

    bart_cfg = BartConfig(
        vocab_size=len(vocab),
        d_model=16,
        encoder_layers=1,
        decoder_layers=1,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=32,
        decoder_ffn_dim=32,
        max_position_embeddings=64,
        bos_token_id=0,
        pad_token_id=1,
        eos_token_id=2,
        decoder_start_token_id=2,
        forced_eos_token_id=2,
        min_length=4,
    )
    BartForConditionalGeneration(bart_cfg).save_pretrained(str(tiny_bart_src))

    out_root = tmp_path / "models_bart_base_sciq"
    best_dir = out_root / "best_model"

    metadata = train_single_model(
        config_path=EXPERIMENTS_CONFIG_DIR / "bart_base.yaml",
        output_root_override=out_root,
        best_model_dir_override=best_dir,
        model_source_override=str(tiny_bart_src),
        dataset_loader=ComparisonDatasetLoader(prepared_dir=data_dir),
        require_gpu=False,
        allow_cpu=True,
        local_files_only=True,
        epochs_override=1,
    )

    assert metadata["model_key"] == "bart_base"
    assert metadata["architecture"] == "BartForConditionalGeneration"
    assert metadata["results"]["best_val_loss"] is not None

    smoke = verify_checkpoint_smoke("bart_base", checkpoint_dir=best_dir, device="cpu")
    assert smoke["architecture"] == "BartForConditionalGeneration"
    assert smoke["smoke_passed"] is True
