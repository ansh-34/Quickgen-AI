"""In-memory quiz storage, answer-hiding projection, and server-side grading."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import threading
import time
from typing import Any, Dict, List, Optional
import uuid

from backend.app.core.config import BackendSettings, settings
from backend.app.core.exceptions import QuizNotFoundError, QuizResultsNotReadyError
from backend.app.schemas.mcq import (
    QuestionResultDetail,
    QuizPublicResponse,
    QuizQuestionPublic,
    QuizSubmissionResponse,
)


@dataclass(frozen=True)
class StoredQuizQuestion:
    """Internal validated MCQ item preserving secret answer and explanation."""

    question_id: str
    index: int
    question: str
    options: List[str]
    correct_answer: str
    difficulty: str
    explanation: str
    source_context: str
    source_document: Optional[str] = None
    source_chunk_id: Optional[str] = None
    retrieval_score: Optional[float] = None


@dataclass
class StoredQuiz:
    """Stored quiz session with optional graded result snapshot."""

    quiz_id: str
    document_name: str
    model_id: str
    model_name: str
    questions: List[StoredQuizQuestion]
    created_at: str
    expires_at: float
    last_submission: Optional[QuizSubmissionResponse] = field(default=None)


class QuizService:
    """Stores validated quizzes securely without exposing answers prior to submission."""

    def __init__(self, app_settings: Optional[BackendSettings] = None) -> None:
        self.settings = app_settings or settings
        self._lock = threading.RLock()
        self._quizzes: Dict[str, StoredQuiz] = {}

    def _evict_expired_locked(self) -> None:
        now = time.time()
        expired = [qid for qid, q in self._quizzes.items() if q.expires_at <= now]
        for qid in expired:
            self._quizzes.pop(qid, None)

    def create_quiz(
        self,
        document_name: str,
        model_id: str,
        model_name: str,
        validated_mcqs: List[Dict[str, Any]],
    ) -> StoredQuiz:
        """Verifies invariants (4 unique options, 1 correct answer) and stores a new quiz."""
        stored_questions: List[StoredQuizQuestion] = []
        for idx, mcq in enumerate(validated_mcqs, start=1):
            options = [str(opt).strip() for opt in (mcq.get("options") or []) if str(opt).strip()]
            correct = str(mcq.get("correct_answer", "")).strip()
            norm_options = [opt.lower() for opt in options]
            if (
                len(options) != 4
                or len(set(norm_options)) != 4
                or sum(1 for o in norm_options if o == correct.lower()) != 1
            ):
                raise ValueError(f"Attempted to store invalid MCQ at index {idx}.")

            stored_questions.append(
                StoredQuizQuestion(
                    question_id=f"q_{idx}_{uuid.uuid4().hex[:8]}",
                    index=idx,
                    question=str(mcq["question"]).strip(),
                    options=options,
                    correct_answer=correct,
                    difficulty=str(mcq.get("difficulty", "Medium")),
                    explanation=str(mcq.get("explanation", "")).strip(),
                    source_context=str(mcq.get("source_context", "")).strip(),
                    source_document=mcq.get("source_document"),
                    source_chunk_id=mcq.get("source_chunk_id"),
                    retrieval_score=mcq.get("retrieval_score"),
                )
            )

        quiz_id = uuid.uuid4().hex[:16]
        stored = StoredQuiz(
            quiz_id=quiz_id,
            document_name=document_name,
            model_id=model_id,
            model_name=model_name,
            questions=stored_questions,
            created_at=datetime.now(timezone.utc).isoformat(),
            expires_at=time.time() + self.settings.quiz_ttl_seconds,
        )

        with self._lock:
            self._evict_expired_locked()
            self._quizzes[quiz_id] = stored

        return stored

    def _get_quiz_locked(self, quiz_id: str) -> StoredQuiz:
        self._evict_expired_locked()
        quiz = self._quizzes.get(quiz_id)
        if quiz is None:
            raise QuizNotFoundError(quiz_id)
        return quiz

    def get_public_quiz(self, quiz_id: str) -> QuizPublicResponse:
        """Returns question stems and shuffled options WITHOUT correct_answer or explanation."""
        with self._lock:
            quiz = self._get_quiz_locked(quiz_id)
            public_questions = [
                QuizQuestionPublic(
                    question_id=q.question_id,
                    index=q.index,
                    question=q.question,
                    options=list(q.options),
                    difficulty=q.difficulty,
                )
                for q in quiz.questions
            ]
            return QuizPublicResponse(
                quiz_id=quiz.quiz_id,
                document_name=quiz.document_name,
                model_id=quiz.model_id,
                model_name=quiz.model_name,
                total_questions=len(public_questions),
                created_at=quiz.created_at,
                questions=public_questions,
            )

    def submit_quiz(
        self,
        quiz_id: str,
        submitted_answers: Dict[str, Optional[str]],
    ) -> QuizSubmissionResponse:
        """Grades user responses server-side and reveals answers & explanations post-submission."""
        with self._lock:
            quiz = self._get_quiz_locked(quiz_id)

            correct_count = 0
            incorrect_count = 0
            unanswered_count = 0
            details: List[QuestionResultDetail] = []

            for q in quiz.questions:
                raw_selected = submitted_answers.get(q.question_id)
                selected_clean = str(raw_selected).strip() if raw_selected is not None else ""
                is_unanswered = not selected_clean
                is_correct = (
                    False
                    if is_unanswered
                    else (selected_clean.lower() == q.correct_answer.strip().lower())
                )

                if is_unanswered:
                    unanswered_count += 1
                elif is_correct:
                    correct_count += 1
                else:
                    incorrect_count += 1

                details.append(
                    QuestionResultDetail(
                        question_id=q.question_id,
                        index=q.index,
                        question=q.question,
                        options=list(q.options),
                        user_selected_answer=selected_clean or None,
                        correct_answer=q.correct_answer,
                        is_correct=is_correct,
                        is_unanswered=is_unanswered,
                        difficulty=q.difficulty,
                        explanation=q.explanation,
                        source_context=q.source_context,
                        source_document=q.source_document,
                        source_chunk_id=q.source_chunk_id,
                        retrieval_score=q.retrieval_score,
                    )
                )

            total = len(quiz.questions)
            percentage = round((correct_count / total) * 100.0, 2) if total > 0 else 0.0
            response = QuizSubmissionResponse(
                quiz_id=quiz.quiz_id,
                document_name=quiz.document_name,
                model_id=quiz.model_id,
                model_name=quiz.model_name,
                total_questions=total,
                correct_answers=correct_count,
                incorrect_answers=incorrect_count,
                unanswered_questions=unanswered_count,
                score=correct_count,
                percentage=percentage,
                submitted_at=datetime.now(timezone.utc).isoformat(),
                results=details,
            )
            quiz.last_submission = response
            return response

    def get_results(self, quiz_id: str) -> QuizSubmissionResponse:
        """Returns the previously graded result snapshot once submitted."""
        with self._lock:
            quiz = self._get_quiz_locked(quiz_id)
            if quiz.last_submission is None:
                raise QuizResultsNotReadyError(quiz_id)
            return quiz.last_submission

    def clear(self) -> None:
        with self._lock:
            self._quizzes.clear()
