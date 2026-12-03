"""Quiz retrieval (answer-safe), submission, and graded results endpoints."""

from fastapi import APIRouter, Depends

from backend.app.dependencies.model_dependencies import get_quiz_service
from backend.app.schemas.mcq import (
    QuizPublicResponse,
    QuizSubmissionRequest,
    QuizSubmissionResponse,
)
from backend.app.services.quiz_service import QuizService

router = APIRouter(prefix="/quizzes", tags=["Quizzes"])


@router.get("/{quiz_id}", response_model=QuizPublicResponse)
def get_quiz(
    quiz_id: str,
    quiz_service: QuizService = Depends(get_quiz_service),
) -> QuizPublicResponse:
    """Returns generated quiz questions and shuffled options without correct answers."""
    return quiz_service.get_public_quiz(quiz_id)


@router.post("/{quiz_id}/submit", response_model=QuizSubmissionResponse)
def submit_quiz(
    quiz_id: str,
    payload: QuizSubmissionRequest,
    quiz_service: QuizService = Depends(get_quiz_service),
) -> QuizSubmissionResponse:
    """Grades user answers server-side and returns score, percentage, answers, and explanations."""
    return quiz_service.submit_quiz(quiz_id=quiz_id, submitted_answers=payload.answers)


@router.get("/{quiz_id}/results", response_model=QuizSubmissionResponse)
def get_quiz_results(
    quiz_id: str,
    quiz_service: QuizService = Depends(get_quiz_service),
) -> QuizSubmissionResponse:
    """Returns graded results after quiz submission."""
    return quiz_service.get_results(quiz_id)
