"""FastAPI dependency providers pulling initialized singletons from app.state."""

from fastapi import Request

from backend.app.services.document_service import DocumentService
from backend.app.services.generation_service import GenerationService
from backend.app.services.model_service import ModelService
from backend.app.services.quiz_service import QuizService


def get_model_service(request: Request) -> ModelService:
    return request.app.state.model_service


def get_document_service(request: Request) -> DocumentService:
    return request.app.state.document_service


def get_generation_service(request: Request) -> GenerationService:
    return request.app.state.generation_service


def get_quiz_service(request: Request) -> QuizService:
    return request.app.state.quiz_service
