"""QuizGen AI FastAPI application factory and lifecycle management."""

from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.routes.generation import router as generation_router
from backend.app.api.routes.health import router as health_router
from backend.app.api.routes.models import router as models_router
from backend.app.api.routes.quizzes import router as quizzes_router
from backend.app.api.routes.upload import router as upload_router
from backend.app.core.config import BackendSettings, settings
from backend.app.core.exceptions import register_exception_handlers
from backend.app.core.logging import get_backend_logger
from backend.app.services.cached_distractor import CachedDistractorGenerator, CachedSpacyPipeline
from backend.app.services.document_service import DocumentService
from backend.app.services.generation_service import GenerationService
from backend.app.services.model_service import ModelService
from backend.app.services.quiz_service import QuizService
from src.document_processing.extractor import DocumentExtractor
from src.mcq_generation.answer_extractor import AnswerExtractor
from src.mcq_generation.mcq_builder import MCQBuilder
from src.nlp.keyword_extractor import KeywordExtractor
from src.nlp.preprocessing import NLPPreprocessor

logger = get_backend_logger("quizgen.backend.main")


def create_app(app_settings: BackendSettings | None = None) -> FastAPI:
    """Builds and configures the FastAPI application with lazy ML model services."""
    cfg = app_settings or settings

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        logger.info("Initializing QuizGen AI Backend services...")
        extractor = DocumentExtractor()
        preprocessor = NLPPreprocessor(use_spacy=True)
        if getattr(preprocessor, "spacy_nlp", None) is not None:
            preprocessor.spacy_nlp = CachedSpacyPipeline(preprocessor.spacy_nlp, max_entries=128)
        shared_spacy = getattr(preprocessor, "spacy_nlp", None)
        keyword_extractor = KeywordExtractor(top_k=10)
        mcq_builder = MCQBuilder(
            answer_extractor=AnswerExtractor(spacy_nlp=shared_spacy),
            distractor_generator=CachedDistractorGenerator(spacy_nlp=shared_spacy),
            max_distractor_retries=1,
        )

        model_service = ModelService(app_settings=cfg)
        document_service = DocumentService(
            app_settings=cfg,
            extractor=extractor,
            preprocessor=preprocessor,
            keyword_extractor=keyword_extractor,
        )
        quiz_service = QuizService(app_settings=cfg)
        generation_service = GenerationService(
            document_service=document_service,
            model_service=model_service,
            quiz_service=quiz_service,
            app_settings=cfg,
            mcq_builder=mcq_builder,
        )

        app.state.model_service = model_service
        app.state.document_service = document_service
        app.state.quiz_service = quiz_service
        app.state.generation_service = generation_service
        logger.info(
            "QuizGen AI Backend ready (default_model=%s, seq2seq models loaded lazily).",
            cfg.default_model_id,
        )
        try:
            yield
        finally:
            model_service.unload()
            document_service.clear()
            quiz_service.clear()
            logger.info("QuizGen AI Backend shutdown complete.")

    app = FastAPI(
        title=cfg.app_name,
        version=cfg.app_version,
        description="Automated Domain-Independent MCQ Generation API",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cfg.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    register_exception_handlers(app)

    app.include_router(health_router, prefix=cfg.api_v1_prefix)
    app.include_router(models_router, prefix=cfg.api_v1_prefix)
    app.include_router(upload_router, prefix=cfg.api_v1_prefix)
    app.include_router(generation_router, prefix=cfg.api_v1_prefix)
    app.include_router(quizzes_router, prefix=cfg.api_v1_prefix)

    return app


app = create_app()
