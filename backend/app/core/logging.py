"""Structured logging utility for the QuizGen AI backend."""

import logging

from src.config import get_logger as _project_get_logger


def get_backend_logger(name: str = "quizgen.backend", level: int = logging.INFO) -> logging.Logger:
    """Reuses the unified QuizGen AI logging formatter across backend modules."""
    return _project_get_logger(name=name, level=level)
