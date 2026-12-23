"""Schemas for quiz retrieval (answer-safe), submission, and graded results."""

from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class QuizQuestionPublic(BaseModel):
    """Public MCQ schema delivered to quiz takers without revealing the correct answer."""

    question_id: str
    index: int
    question: str
    options: List[str] = Field(min_length=4, max_length=4)
    difficulty: str


class QuizPublicResponse(BaseModel):
    """Complete public quiz payload safe to render prior to submission."""

    quiz_id: str
    document_name: str
    model_id: str
    model_name: str
    total_questions: int
    created_at: str
    questions: List[QuizQuestionPublic]


class QuizSubmissionRequest(BaseModel):
    """Submitted answer map keyed by question_id -> selected option text (or None)."""

    answers: Dict[str, Optional[str]] = Field(
        default_factory=dict,
        description="Mapping of question_id to selected option text (null/empty if unanswered).",
    )


class QuestionResultDetail(BaseModel):
    """Graded question review item returned ONLY after quiz submission."""

    question_id: str
    index: int
    question: str
    options: List[str]
    user_selected_answer: Optional[str] = None
    correct_answer: str
    is_correct: bool
    is_unanswered: bool
    difficulty: str
    explanation: str
    source_context: str
    source_document: Optional[str] = None
    source_chunk_id: Optional[str] = None
    retrieval_score: Optional[float] = None


class QuizSubmissionResponse(BaseModel):
    """Full quiz grading summary and per-question answer breakdown."""

    quiz_id: str
    document_name: str
    model_id: str
    model_name: str
    total_questions: int
    correct_answers: int
    incorrect_answers: int
    unanswered_questions: int
    score: int
    percentage: float
    submitted_at: str
    results: List[QuestionResultDetail]
