"""QuizGen AI - Phase 3: Answer Extraction, Distractor Generation & MCQ Validation.

This package provides:
- Grounded answer candidate extraction and context validation (`AnswerExtractor`)
- Multi-source distractor generation via WordNet, spaCy, and Sentence Transformers (`DistractorGenerator`)
- Pedagogical rule-based difficulty classification (`DifficultyClassifier`)
- Comprehensive structural, lexical, and grounding validation (`MCQValidator`)
- Master MCQ assembly and orchestration pipeline (`MCQBuilder`, `CompleteMCQ`)
"""

from src.mcq_generation.answer_extractor import (
    AnswerCandidate,
    AnswerExtractionResult,
    AnswerExtractor,
)
from src.mcq_generation.distractor_generator import (
    DistractorGenerator,
    DistractorResult,
    ScoredDistractor,
)
from src.mcq_generation.difficulty_classifier import (
    DifficultyClassifier,
    DifficultyResult,
)
from src.mcq_generation.mcq_validator import (
    MCQValidator,
    ValidationResult,
)
from src.mcq_generation.mcq_builder import (
    CompleteMCQ,
    MCQBuilder,
)

__all__ = [
    "AnswerCandidate",
    "AnswerExtractionResult",
    "AnswerExtractor",
    "DistractorGenerator",
    "DistractorResult",
    "ScoredDistractor",
    "DifficultyClassifier",
    "DifficultyResult",
    "MCQValidator",
    "ValidationResult",
    "CompleteMCQ",
    "MCQBuilder",
]

