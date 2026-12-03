"""Configuration settings for QuizGen AI Phase 1.

Provides project-wide paths, model parameters, and default values.
Follows clean modular design and avoids hardcoded paths across modules.
"""

from pathlib import Path
import logging
import sys

# Base directories
CONFIG_FILE_PATH = Path(__file__).resolve()
PROJECT_ROOT = CONFIG_FILE_PATH.parent.parent

# Data directories
DATASET_DIR = PROJECT_ROOT / "dataset"
RAW_DATA_DIR = DATASET_DIR / "raw"
PROCESSED_DATA_DIR = DATASET_DIR / "processed"

# Output directories
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
EXTRACTED_TEXT_DIR = OUTPUTS_DIR / "extracted_text"
PROCESSED_JSON_DIR = OUTPUTS_DIR / "processed_json"
EVALUATION_OUTPUTS_DIR = OUTPUTS_DIR / "evaluation"
MCQS_OUTPUT_DIR = OUTPUTS_DIR / "generated_mcqs"

# Model and Config directories (Phase 2 & Phase 3)
MODELS_DIR = PROJECT_ROOT / "models"
QUESTION_GEN_MODEL_DIR = MODELS_DIR / "question_generation"
FINETUNED_QG_MODEL_DIR = MODELS_DIR / "t5_sciq_finetuned" / "best_model"
ACTIVE_QG_MODEL_DIR = (
    FINETUNED_QG_MODEL_DIR if FINETUNED_QG_MODEL_DIR.exists() else QUESTION_GEN_MODEL_DIR
)
CONFIGS_DIR = PROJECT_ROOT / "configs"
PREPARED_DATA_DIR = PROCESSED_DATA_DIR / "question_generation"

# Ensure essential directories exist
for directory in [
    RAW_DATA_DIR,
    PROCESSED_DATA_DIR,
    PREPARED_DATA_DIR,
    EXTRACTED_TEXT_DIR,
    PROCESSED_JSON_DIR,
    EVALUATION_OUTPUTS_DIR,
    MCQS_OUTPUT_DIR,
    QUESTION_GEN_MODEL_DIR,
    CONFIGS_DIR,
]:
    directory.mkdir(parents=True, exist_ok=True)

# Dataset configuration
DATASET_NAME = "allenai/sciq"
DATASET_SPLITS = ["train", "validation", "test"]

# Document extraction configuration
SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".pptx", ".txt"}

# NLP preprocessing configuration
SPACY_MODEL = "en_core_web_sm"

# Keyword extraction configuration
DEFAULT_TOP_K_KEYWORDS = 10
TFIDF_NGRAM_RANGE = (1, 2)
TFIDF_MAX_FEATURES = 1000

# Important sentence extraction configuration
DEFAULT_TOP_N_SENTENCES = 5
MIN_SENTENCE_WORDS = 5
MAX_SENTENCE_WORDS = 60

# Question Generation (Phase 2) Transformer configuration
DEFAULT_BASE_MODEL = "google-t5/t5-small"
FALLBACK_BASE_MODEL = "t5-small"
ALTERNATIVE_BASE_MODEL = "google/flan-t5-small"
DEFAULT_MAX_INPUT_LENGTH = 512
DEFAULT_MAX_TARGET_LENGTH = 64
DEFAULT_BATCH_SIZE = 8
DEFAULT_LEARNING_RATE = 5e-4
DEFAULT_EPOCHS = 3
DEFAULT_WEIGHT_DECAY = 0.01
DEFAULT_BEAM_SIZE = 4
QUESTION_PROMPT_PREFIX = "generate question: context: {context} answer: {answer}"

# MCQ Construction & Distractor Generation (Phase 3) configuration
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
NUM_DISTRACTORS_REQUIRED = 3
TOTAL_MCQ_OPTIONS = 4
MIN_DISTRACTOR_SIMILARITY = 0.20
MAX_DISTRACTOR_SIMILARITY = 0.88
MIN_VALIDATION_SCORE = 0.70
VALID_DIFFICULTY_LEVELS = ("Easy", "Medium", "Hard")

# Logging setup utility
def get_logger(name: str = "QuizGen-AI", level: int = logging.INFO) -> logging.Logger:
    """Configures and returns a standard formatted logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        formatter = logging.Formatter(
            fmt="[%(asctime)s] [%(levelname)s] [%(name)s]: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(level)
    return logger

