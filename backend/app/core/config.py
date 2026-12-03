"""Centralized configuration for the QuizGen AI FastAPI backend."""

from dataclasses import dataclass
import os
from pathlib import Path
import sys
import tempfile
from typing import Dict, List, Tuple

BACKEND_DIR = Path(__file__).resolve().parent.parent.parent
PROJECT_ROOT = BACKEND_DIR.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


@dataclass(frozen=True)
class BackendModelConfig:
    """Metadata and local checkpoint location for one supported Seq2Seq model."""

    model_id: str
    display_name: str
    description: str
    architecture: str
    checkpoint_dir: Path
    is_default: bool = False
    parameter_count: int = 0


def _parse_cors_origins(raw: str) -> List[str]:
    origins = [item.strip() for item in raw.split(",") if item.strip()]
    return origins or ["http://localhost:3000", "http://127.0.0.1:3000"]


class BackendSettings:
    """Environment-driven application configuration separated from business logic."""

    def __init__(self) -> None:
        self.app_name: str = "QuizGen AI API"
        self.app_version: str = "1.0.0"
        self.api_v1_prefix: str = "/api/v1"
        self.environment: str = os.getenv("QUIZGEN_ENV", "development")

        self.models_root: Path = Path(
            os.getenv("QUIZGEN_MODELS_DIR", str(PROJECT_ROOT / "models"))
        ).resolve()
        self.default_model_id: str = os.getenv("QUIZGEN_DEFAULT_MODEL", "flan-t5-base")

        max_mb = float(os.getenv("QUIZGEN_MAX_UPLOAD_SIZE_MB", "15"))
        self.max_upload_size_bytes: int = int(max_mb * 1024 * 1024)
        self.allowed_extensions: Tuple[str, ...] = (".pdf", ".docx", ".pptx", ".txt")

        self.temp_upload_dir: Path = Path(
            os.getenv(
                "QUIZGEN_TEMP_UPLOAD_DIR",
                str(Path(tempfile.gettempdir()) / "quizgen_ai_uploads"),
            )
        ).resolve()
        self.temp_upload_dir.mkdir(parents=True, exist_ok=True)

        self.generation_timeout_seconds: float = float(
            os.getenv("QUIZGEN_GENERATION_TIMEOUT_SECONDS", "180")
        )
        self.max_questions_limit: int = int(os.getenv("QUIZGEN_MAX_QUESTIONS_LIMIT", "25"))
        self.default_num_questions: int = int(os.getenv("QUIZGEN_DEFAULT_NUM_QUESTIONS", "5"))
        self.default_num_beams: int = int(os.getenv("QUIZGEN_DEFAULT_NUM_BEAMS", "2"))
        self.enable_cpu_int8_quantization: bool = (
            os.getenv("QUIZGEN_CPU_INT8_QUANTIZATION", "false").lower() == "true"
        )
        self.chunk_target_words: int = int(os.getenv("QUIZGEN_CHUNK_TARGET_WORDS", "320"))
        self.document_ttl_seconds: int = int(os.getenv("QUIZGEN_DOCUMENT_TTL_SECONDS", "3600"))
        self.quiz_ttl_seconds: int = int(os.getenv("QUIZGEN_QUIZ_TTL_SECONDS", "7200"))
        self.keep_single_model_loaded: bool = (
            os.getenv("QUIZGEN_KEEP_SINGLE_MODEL_LOADED", "true").lower() == "true"
        )

        self.cors_origins: List[str] = _parse_cors_origins(
            os.getenv(
                "QUIZGEN_CORS_ORIGINS",
                "http://localhost:3000,http://127.0.0.1:3000",
            )
        )

    def get_model_registry(self) -> Dict[str, BackendModelConfig]:
        """Returns the immutable model registry mapped to local verified checkpoints."""
        return {
            "flan-t5-base": BackendModelConfig(
                model_id="flan-t5-base",
                display_name="FLAN-T5-base",
                description=(
                    "Default instruction-tuned Seq2Seq model; achieved the highest overall "
                    "automated question-generation quality pass rate in benchmark evaluation."
                ),
                architecture="T5ForConditionalGeneration",
                checkpoint_dir=(self.models_root / "flan_t5_base_sciq" / "best_model").resolve(),
                is_default=True,
                parameter_count=247_577_856,
            ),
            "t5-base": BackendModelConfig(
                model_id="t5-base",
                display_name="T5-base",
                description=(
                    "223M-parameter general Seq2Seq model fine-tuned on SciQ for "
                    "contextual educational question generation."
                ),
                architecture="T5ForConditionalGeneration",
                checkpoint_dir=(self.models_root / "t5_base_sciq" / "best_model").resolve(),
                is_default=False,
                parameter_count=222_903_552,
            ),
            "t5-small": BackendModelConfig(
                model_id="t5-small",
                display_name="T5-small",
                description=(
                    "Lightweight 60.5M-parameter baseline model optimized for low latency on CPU."
                ),
                architecture="T5ForConditionalGeneration",
                checkpoint_dir=(self.models_root / "t5_sciq_finetuned" / "best_model").resolve(),
                is_default=False,
                parameter_count=60_506_624,
            ),
            "bart-base": BackendModelConfig(
                model_id="bart-base",
                display_name="BART-base",
                description=(
                    "139M-parameter denoising encoder-decoder model using the fresh rerun checkpoint."
                ),
                architecture="BartForConditionalGeneration",
                checkpoint_dir=(self.models_root / "bart_base_sciq_rerun" / "best_model").resolve(),
                is_default=False,
                parameter_count=139_420_416,
            ),
        }


settings = BackendSettings()

MODEL_ID_ALIASES: Dict[str, str] = {
    "flan-t5-base": "flan-t5-base",
    "flan_t5_base": "flan-t5-base",
    "t5-base": "t5-base",
    "t5_base": "t5-base",
    "t5-small": "t5-small",
    "t5_small": "t5-small",
    "bart-base": "bart-base",
    "bart_base": "bart-base",
}
