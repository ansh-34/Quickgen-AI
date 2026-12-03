"""Health check endpoint."""

from fastapi import APIRouter, Depends
import torch

from backend.app.core.config import settings
from backend.app.dependencies.model_dependencies import get_model_service
from backend.app.schemas.generation import HealthResponse
from backend.app.services.model_service import ModelService

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
def health_check(
    model_service: ModelService = Depends(get_model_service),
) -> HealthResponse:
    """Returns backend health, compute device, and lazy model service state."""
    models = model_service.list_models()
    available_count = sum(1 for m in models if m["available"])
    loaded_id = model_service.get_loaded_model_id()
    cuda_available = bool(torch.cuda.is_available())

    return HealthResponse(
        status="ok",
        version=settings.app_version,
        device="cuda" if cuda_available else "cpu",
        cuda_available=cuda_available,
        default_model_id=settings.default_model_id,
        available_models_count=available_count,
        loaded_model_id=loaded_id,
        model_service_status="ready" if available_count > 0 else "degraded",
    )
