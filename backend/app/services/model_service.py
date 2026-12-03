"""Lazy local-only Transformer model registry and QuestionGenerator loader."""

from dataclasses import dataclass
import gc
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional

import torch
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from backend.app.core.config import (
    MODEL_ID_ALIASES,
    BackendModelConfig,
    BackendSettings,
    settings,
)
from backend.app.core.exceptions import ModelNotFoundError, ModelUnavailableError
from backend.app.core.logging import get_backend_logger
from src.config import DEFAULT_MAX_INPUT_LENGTH, DEFAULT_MAX_TARGET_LENGTH
from src.question_generation.inference import QuestionGenerator
from src.question_generation.tokenizer import QuestionTokenizer

logger = get_backend_logger("quizgen.backend.model_service")

REQUIRED_WEIGHT_FILES = ("model.safetensors", "pytorch_model.bin")
TOKENIZER_MARKER_FILES = ("tokenizer.json", "tokenizer_config.json", "spiece.model", "vocab.json")


def normalize_model_id(raw_model_id: str) -> str:
    """Resolves user/API model IDs (including underscore aliases) into canonical slugs."""
    normalized = str(raw_model_id or "").strip().lower().replace(" ", "-")
    if normalized in MODEL_ID_ALIASES:
        return MODEL_ID_ALIASES[normalized]
    raise ModelNotFoundError(raw_model_id)


def is_checkpoint_available(checkpoint_dir: Path) -> bool:
    """Checks that local config, weights, and tokenizer files exist on disk."""
    if not checkpoint_dir.is_dir():
        return False
    has_config = (checkpoint_dir / "config.json").is_file()
    has_weights = any((checkpoint_dir / fname).is_file() for fname in REQUIRED_WEIGHT_FILES)
    has_tokenizer = any((checkpoint_dir / fname).is_file() for fname in TOKENIZER_MARKER_FILES)
    return has_config and has_weights and has_tokenizer


class LazyModelQuestionGenerator(QuestionGenerator):
    """Adapter reusing Phase 2 QuestionGenerator logic with preloaded AutoModel/AutoTokenizer."""

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        checkpoint_dir: Path,
        device: torch.device,
        default_num_beams: int = 4,
    ) -> None:
        self.device = device
        self.max_input_length = DEFAULT_MAX_INPUT_LENGTH
        self.max_target_length = DEFAULT_MAX_TARGET_LENGTH
        self.default_num_beams = default_num_beams
        self.model_path = checkpoint_dir
        self.model = model
        self.model.eval()
        self.tokenizer = QuestionTokenizer(
            tokenizer=tokenizer,
            max_input_length=DEFAULT_MAX_INPUT_LENGTH,
            max_target_length=DEFAULT_MAX_TARGET_LENGTH,
        )


@dataclass
class LoadedModelEntry:
    """Active in-memory model bundle for one Seq2Seq checkpoint."""

    config: BackendModelConfig
    device: torch.device
    generator: QuestionGenerator


class ModelService:
    """Manages local model verification and lazy single-model loading without network downloads."""

    def __init__(self, app_settings: Optional[BackendSettings] = None) -> None:
        self.settings = app_settings or settings
        self.registry: Dict[str, BackendModelConfig] = self.settings.get_model_registry()
        self._lock = threading.RLock()
        self._loaded_entry: Optional[LoadedModelEntry] = None

    @staticmethod
    def resolve_device() -> torch.device:
        """Selects CUDA automatically when available, otherwise CPU."""
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def get_model_config(self, model_id: str) -> BackendModelConfig:
        """Returns BackendModelConfig for a canonical or aliased model identifier."""
        canonical = normalize_model_id(model_id)
        if canonical not in self.registry:
            raise ModelNotFoundError(model_id)
        return self.registry[canonical]

    def list_models(self) -> List[Dict[str, Any]]:
        """Lists all registered models with availability and runtime loaded status."""
        with self._lock:
            loaded_id = self._loaded_entry.config.model_id if self._loaded_entry else None
            results: List[Dict[str, Any]] = []
            for cfg in self.registry.values():
                results.append(
                    {
                        "model_id": cfg.model_id,
                        "display_name": cfg.display_name,
                        "description": cfg.description,
                        "architecture": cfg.architecture,
                        "parameter_count": cfg.parameter_count,
                        "is_default": cfg.is_default,
                        "available": is_checkpoint_available(cfg.checkpoint_dir),
                        "loaded": loaded_id == cfg.model_id,
                    }
                )
            return results

    def get_model_status(self, model_id: str) -> Dict[str, Any]:
        """Returns availability and active device status for one registered model."""
        cfg = self.get_model_config(model_id)
        with self._lock:
            is_loaded = bool(
                self._loaded_entry and self._loaded_entry.config.model_id == cfg.model_id
            )
            device_str = str(self._loaded_entry.device) if is_loaded and self._loaded_entry else None
            return {
                "model_id": cfg.model_id,
                "display_name": cfg.display_name,
                "architecture": cfg.architecture,
                "parameter_count": cfg.parameter_count,
                "is_default": cfg.is_default,
                "available": is_checkpoint_available(cfg.checkpoint_dir),
                "loaded": is_loaded,
                "device": device_str,
            }

    def get_loaded_model_id(self) -> Optional[str]:
        """Returns currently loaded model_id, or None when idle before first inference."""
        with self._lock:
            return self._loaded_entry.config.model_id if self._loaded_entry else None

    def _unload_current_locked(self) -> None:
        if self._loaded_entry is None:
            return
        prev_id = self._loaded_entry.config.model_id
        self._loaded_entry = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        logger.info("Unloaded previous model '%s' to keep memory usage bounded.", prev_id)

    def get_generator(self, model_id: Optional[str] = None) -> LoadedModelEntry:
        """Lazily loads the requested local checkpoint strictly offline and returns its generator."""
        target_id = model_id or self.settings.default_model_id
        cfg = self.get_model_config(target_id)

        with self._lock:
            if self._loaded_entry and self._loaded_entry.config.model_id == cfg.model_id:
                return self._loaded_entry

            if not is_checkpoint_available(cfg.checkpoint_dir):
                raise ModelUnavailableError(
                    f"Model '{cfg.display_name}' is not available on disk. Please verify checkpoint files."
                )

            if self.settings.keep_single_model_loaded:
                self._unload_current_locked()

            device = self.resolve_device()
            source_dir = str(cfg.checkpoint_dir)
            logger.info("Lazily loading local checkpoint '%s' on %s...", cfg.model_id, device)
            try:
                tokenizer = AutoTokenizer.from_pretrained(source_dir, local_files_only=True)
                model = AutoModelForSeq2SeqLM.from_pretrained(source_dir, local_files_only=True)
                model = model.to(device)
                model.eval()
                for param in model.parameters():
                    param.requires_grad = False

                if device.type == "cpu" and getattr(self.settings, "enable_cpu_int8_quantization", False):
                    try:
                        quant_fn = getattr(torch.ao.quantization, "quantize_dynamic", None) or getattr(
                            torch.quantization, "quantize_dynamic", None
                        )
                        if quant_fn is not None:
                            model = quant_fn(model, {torch.nn.Linear}, dtype=torch.qint8)
                            logger.info("Applied dynamic INT8 quantization on CPU for '%s'.", cfg.model_id)
                    except Exception as q_exc:
                        logger.warning("Skipping CPU INT8 quantization for '%s': %s", cfg.model_id, q_exc)

                generator = LazyModelQuestionGenerator(
                    model=model,
                    tokenizer=tokenizer,
                    checkpoint_dir=cfg.checkpoint_dir,
                    device=device,
                    default_num_beams=self.settings.default_num_beams,
                )
            except Exception as exc:
                logger.error("Failed loading model '%s': %s", cfg.model_id, exc, exc_info=True)
                raise ModelUnavailableError(
                    f"Failed to load model '{cfg.display_name}' from local checkpoint."
                ) from exc

            self._loaded_entry = LoadedModelEntry(
                config=cfg,
                device=device,
                generator=generator,
            )
            logger.info("Model '%s' ready for inference on %s.", cfg.model_id, device)
            return self._loaded_entry

    def unload(self) -> None:
        """Releases any loaded model from memory cleanly (called at shutdown)."""
        with self._lock:
            self._unload_current_locked()
