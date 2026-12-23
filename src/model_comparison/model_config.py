"""Model registry, shared prompt/decoding contracts, and experiment config for Phase 4."""

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Tuple

from src.config import (
    DEFAULT_BEAM_SIZE,
    DEFAULT_MAX_INPUT_LENGTH,
    DEFAULT_MAX_TARGET_LENGTH,
    FINETUNED_QG_MODEL_DIR,
    MODELS_DIR,
    OUTPUTS_DIR,
    PREPARED_DATA_DIR,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    QUESTION_PROMPT_PREFIX,
)

COMPARISON_OUTPUT_DIR: Path = OUTPUTS_DIR / "model_comparison"
EXPERIMENTS_TRAINING_DIR: Path = PROJECT_ROOT / "experiments" / "training"
EXPERIMENTS_CONFIG_DIR: Path = EXPERIMENTS_TRAINING_DIR / "configs"

UNIFIED_PROMPT_TEMPLATE: str = QUESTION_PROMPT_PREFIX


def format_qg_prompt(context: str, answer: str, template: str = UNIFIED_PROMPT_TEMPLATE) -> str:
    """Formats a context-answer pair into the exact unified QG training/inference prompt."""
    clean_ctx = " ".join(str(context).strip().split())
    clean_ans = " ".join(str(answer).strip().split())
    return template.format(context=clean_ctx, answer=clean_ans)


@dataclass(frozen=True)
class DecodingSettings:
    """Identical decoding settings enforced across all compared Seq2Seq models."""

    max_input_length: int = DEFAULT_MAX_INPUT_LENGTH
    max_new_tokens: int = DEFAULT_MAX_TARGET_LENGTH
    num_beams: int = DEFAULT_BEAM_SIZE
    early_stopping: bool = True
    no_repeat_ngram_size: int = 2
    length_penalty: float = 1.0
    do_sample: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """Returns a JSON-serializable dictionary of decoding parameters."""
        return asdict(self)


DEFAULT_DECODING_SETTINGS = DecodingSettings()


@dataclass(frozen=True)
class TrainingHyperparameters:
    """Recorded or target fine-tuning hyperparameters for a comparison model."""

    learning_rate: float
    num_train_epochs: int
    per_device_train_batch_size: int
    per_device_eval_batch_size: int
    gradient_accumulation_steps: int
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    max_input_length: int = DEFAULT_MAX_INPUT_LENGTH
    max_target_length: int = DEFAULT_MAX_TARGET_LENGTH
    precision: str = "fp16"
    seed: int = 42

    @property
    def effective_batch_size(self) -> int:
        """Returns total micro-batches accumulated per optimizer update."""
        return self.per_device_train_batch_size * self.gradient_accumulation_steps

    def to_dict(self) -> Dict[str, Any]:
        """Returns a JSON-serializable dictionary including effective batch size."""
        data = asdict(self)
        data["effective_batch_size"] = self.effective_batch_size
        return data


@dataclass(frozen=True)
class ModelSpec:
    """Full specification for one candidate Seq2Seq model in the comparative study."""

    key: str
    display_name: str
    hf_model_id: str
    family: str
    tokenizer_type: str
    output_root: Path
    checkpoint_dir: Path
    is_baseline_readonly: bool
    expected_architectures: Tuple[str, ...]
    training_config: TrainingHyperparameters
    config_difference_note: str
    prompt_template: str = UNIFIED_PROMPT_TEMPLATE
    decoding_settings: DecodingSettings = field(default_factory=DecodingSettings)

    def format_prompt(self, context: str, answer: str) -> str:
        """Formats context and answer using this spec's shared prompt template."""
        return format_qg_prompt(context=context, answer=answer, template=self.prompt_template)

    def to_dict(self) -> Dict[str, Any]:
        """Serializes the specification cleanly for comparison reports and manifests."""
        return {
            "key": self.key,
            "display_name": self.display_name,
            "hf_model_id": self.hf_model_id,
            "family": self.family,
            "tokenizer_type": self.tokenizer_type,
            "output_root": str(self.output_root),
            "checkpoint_dir": str(self.checkpoint_dir),
            "is_baseline_readonly": self.is_baseline_readonly,
            "expected_architectures": list(self.expected_architectures),
            "prompt_template": self.prompt_template,
            "training_config": self.training_config.to_dict(),
            "decoding_settings": self.decoding_settings.to_dict(),
            "config_difference_note": self.config_difference_note,
        }


def _resolve_bart_output_root() -> Path:
    rerun_dir = MODELS_DIR / "bart_base_sciq_rerun"
    if (rerun_dir / "best_model").is_dir():
        return rerun_dir
    return MODELS_DIR / "bart_base_sciq"


_BART_OUTPUT_ROOT = _resolve_bart_output_root()


MODEL_REGISTRY: Dict[str, ModelSpec] = {
    "t5_small": ModelSpec(
        key="t5_small",
        display_name="T5-small (Baseline)",
        hf_model_id="google-t5/t5-small",
        family="t5",
        tokenizer_type="SentencePiece",
        output_root=MODELS_DIR / "t5_sciq_finetuned",
        checkpoint_dir=FINETUNED_QG_MODEL_DIR,
        is_baseline_readonly=True,
        expected_architectures=("T5ForConditionalGeneration",),
        training_config=TrainingHyperparameters(
            learning_rate=3e-4,
            num_train_epochs=4,
            per_device_train_batch_size=8,
            per_device_eval_batch_size=8,
            gradient_accumulation_steps=2,
            weight_decay=0.01,
            warmup_ratio=0.0,
            precision="fp16",
            seed=42,
        ),
        config_difference_note=(
            "Pre-existing read-only Kaggle GPU baseline checkpoint "
            "(4 epochs, lr=3e-4, batch_size=8, grad_accum=2, warmup_steps=0, fp16=True, seed=42). "
            "Exact Kaggle data-filtering provenance beyond training_args.bin is documented as limited."
        ),
    ),
    "t5_base": ModelSpec(
        key="t5_base",
        display_name="T5-base",
        hf_model_id="google-t5/t5-base",
        family="t5",
        tokenizer_type="SentencePiece",
        output_root=MODELS_DIR / "t5_base_sciq",
        checkpoint_dir=MODELS_DIR / "t5_base_sciq" / "best_model",
        is_baseline_readonly=False,
        expected_architectures=("T5ForConditionalGeneration",),
        training_config=TrainingHyperparameters(
            learning_rate=3e-4,
            num_train_epochs=4,
            per_device_train_batch_size=8,
            per_device_eval_batch_size=8,
            gradient_accumulation_steps=2,
            weight_decay=0.01,
            warmup_ratio=0.05,
            precision="fp16",
            seed=42,
        ),
        config_difference_note=(
            "Matches baseline T5-small effective batch size (16), epochs (4), and lr (3e-4); "
            "uses warmup_ratio=0.05 for larger 223M parameter stability and bf16/fp16 depending on GPU support."
        ),
    ),
    "flan_t5_base": ModelSpec(
        key="flan_t5_base",
        display_name="FLAN-T5-base",
        hf_model_id="google/flan-t5-base",
        family="flan_t5",
        tokenizer_type="SentencePiece",
        output_root=MODELS_DIR / "flan_t5_base_sciq",
        checkpoint_dir=MODELS_DIR / "flan_t5_base_sciq" / "best_model",
        is_baseline_readonly=False,
        expected_architectures=("T5ForConditionalGeneration",),
        training_config=TrainingHyperparameters(
            learning_rate=1e-4,
            num_train_epochs=4,
            per_device_train_batch_size=8,
            per_device_eval_batch_size=8,
            gradient_accumulation_steps=2,
            weight_decay=0.01,
            warmup_ratio=0.05,
            precision="bf16",
            seed=42,
        ),
        config_difference_note=(
            "Instruction-tuned FLAN-T5-base uses lr=1e-4 (vs 3e-4 for pre-trained T5) to avoid "
            "overwriting instruction priors, and prefers bf16 precision because FLAN-T5 activations can "
            "overflow fp16 (falls back to fp32/safe mixed precision if bf16 hardware is unavailable)."
        ),
    ),
    "bart_base": ModelSpec(
        key="bart_base",
        display_name="BART-base",
        hf_model_id="facebook/bart-base",
        family="bart",
        tokenizer_type="Byte-Level BPE",
        output_root=_BART_OUTPUT_ROOT,
        checkpoint_dir=_BART_OUTPUT_ROOT / "best_model",
        is_baseline_readonly=False,
        expected_architectures=("BartForConditionalGeneration",),
        training_config=TrainingHyperparameters(
            learning_rate=3e-5,
            num_train_epochs=4,
            per_device_train_batch_size=8,
            per_device_eval_batch_size=8,
            gradient_accumulation_steps=2,
            weight_decay=0.01,
            warmup_ratio=0.05,
            precision="fp16",
            seed=42,
        ),
        config_difference_note=(
            "BART-base uses standard AdamW transformer lr=3e-5 (vs 3e-4 for T5 relative-bias architecture, "
            "which diverges on BART) and Byte-Level BPE special tokens (pad_token_id=1, eos/decoder_start=2) "
            "while preserving identical prompt, splits, epochs (4), effective batch size (16), and decoding."
        ),
    ),
}

_MODEL_KEY_ALIASES: Dict[str, str] = {
    "t5-small": "t5_small",
    "t5_small": "t5_small",
    "t5-base": "t5_base",
    "t5_base": "t5_base",
    "flan-t5-base": "flan_t5_base",
    "flan_t5_base": "flan_t5_base",
    "bart-base": "bart_base",
    "bart_base": "bart_base",
}


def normalize_model_key(model_key: str) -> str:
    """Resolves user-facing model keys or hyphenated aliases into canonical registry keys."""
    normalized = str(model_key).strip().lower().replace(" ", "_")
    if normalized in _MODEL_KEY_ALIASES:
        return _MODEL_KEY_ALIASES[normalized]
    valid = ", ".join(MODEL_REGISTRY.keys())
    raise KeyError(f"Unknown comparison model key '{model_key}'. Expected one of: {valid}")


def get_model_spec(model_key: str) -> ModelSpec:
    """Returns the ModelSpec for a canonical or aliased model key."""
    return MODEL_REGISTRY[normalize_model_key(model_key)]


def list_model_specs(include_baseline: bool = True) -> List[ModelSpec]:
    """Lists configured comparison ModelSpecs in canonical order."""
    specs = list(MODEL_REGISTRY.values())
    if include_baseline:
        return specs
    return [spec for spec in specs if not spec.is_baseline_readonly]


def get_comparison_manifest() -> Dict[str, Any]:
    """Builds a reproducible JSON-serializable manifest of shared and per-model settings."""
    return {
        "dataset_paths": {
            "prepared_dir": str(PREPARED_DATA_DIR),
            "processed_dir": str(PROCESSED_DATA_DIR),
            "train_file": str(PREPARED_DATA_DIR / "train_prepared.json"),
            "validation_file": str(PREPARED_DATA_DIR / "validation_prepared.json"),
            "test_file": str(PREPARED_DATA_DIR / "test_prepared.json"),
        },
        "shared_contract": {
            "prompt_template": UNIFIED_PROMPT_TEMPLATE,
            "decoding_settings": DEFAULT_DECODING_SETTINGS.to_dict(),
        },
        "models": {key: spec.to_dict() for key, spec in MODEL_REGISTRY.items()},
    }
