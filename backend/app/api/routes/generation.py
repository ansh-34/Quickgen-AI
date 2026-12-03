"""MCQ generation endpoint using lazy-loaded Transformer models and Phase 1-3 pipeline."""

from fastapi import APIRouter, Depends

from backend.app.dependencies.model_dependencies import get_generation_service
from backend.app.schemas.generation import GenerationRequest, GenerationResponse
from backend.app.services.generation_service import GenerationService

router = APIRouter(tags=["Generation"])


@router.post("/generate", response_model=GenerationResponse)
async def generate_quiz(
    request: GenerationRequest,
    generation_service: GenerationService = Depends(get_generation_service),
) -> GenerationResponse:
    """Generates validated four-option MCQs from an uploaded document or text."""
    return await generation_service.generate_quiz(request)
