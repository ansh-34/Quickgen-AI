"""Model registry and runtime load status endpoints."""

from fastapi import APIRouter, Depends

from backend.app.core.config import settings
from backend.app.dependencies.model_dependencies import get_model_service
from backend.app.schemas.generation import ModelsListResponse, ModelStatusResponse, ModelSummary
from backend.app.services.model_service import ModelService

router = APIRouter(prefix="/models", tags=["Models"])


@router.get("", response_model=ModelsListResponse)
def list_available_models(
    model_service: ModelService = Depends(get_model_service),
) -> ModelsListResponse:
    """Lists all four trained question-generation models with local availability."""
    summaries = [ModelSummary(**item) for item in model_service.list_models()]
    return ModelsListResponse(
        default_model_id=settings.default_model_id,
        models=summaries,
    )


@router.get("/{model_id}/status", response_model=ModelStatusResponse)
def get_model_status(
    model_id: str,
    model_service: ModelService = Depends(get_model_service),
) -> ModelStatusResponse:
    """Returns availability and lazy-loaded memory status for one model."""
    status_data = model_service.get_model_status(model_id)
    return ModelStatusResponse(**status_data)
