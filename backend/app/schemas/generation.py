"""Schemas for health checks, model registry endpoints, and quiz generation."""

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field, model_validator


class HealthResponse(BaseModel):
    """Health check response summarizing device availability and model service state."""

    status: str
    version: str
    device: str
    cuda_available: bool
    default_model_id: str
    available_models_count: int
    loaded_model_id: Optional[str] = None
    model_service_status: str


class ModelSummary(BaseModel):
    """Public summary metadata for a trained question-generation Transformer."""

    model_id: str
    display_name: str
    description: str
    architecture: str
    parameter_count: int
    is_default: bool
    available: bool
    loaded: bool


class ModelsListResponse(BaseModel):
    """Response listing all supported trained models."""

    default_model_id: str
    models: List[ModelSummary]


class ModelStatusResponse(BaseModel):
    """Detailed availability and runtime load state for one model."""

    model_id: str
    display_name: str
    architecture: str
    parameter_count: int
    is_default: bool
    available: bool
    loaded: bool
    device: Optional[str] = None


class GenerationRequest(BaseModel):
    """Request payload for end-to-end MCQ generation from uploaded document or text."""

    document_id: Optional[str] = Field(
        default=None,
        description="Identifier returned by POST /api/v1/documents/upload.",
    )
    document_ids: Optional[List[str]] = Field(
        default=None,
        description="Optional list of uploaded document IDs for multi-document RAG quiz generation.",
    )
    raw_text: Optional[str] = Field(
        default=None,
        min_length=40,
        max_length=150_000,
        description="Optional direct study text when generating without an uploaded file.",
    )
    document_name: Optional[str] = Field(
        default="Study Notes",
        max_length=120,
    )
    model_id: str = Field(
        default="flan-t5-base",
        description="Model identifier: flan-t5-base, t5-base, t5-small, or bart-base.",
    )
    num_questions: int = Field(
        default=5,
        ge=1,
        le=25,
        description="Target number of validated MCQs to generate.",
    )
    difficulty: Literal["Any", "Easy", "Medium", "Hard"] = Field(
        default="Any",
        description="Optional difficulty preference filter.",
    )
    speed_mode: Literal["fast", "balanced", "quality"] = Field(
        default="fast",
        description="Latency/quality preset: fast (2 beams, 1 retry), balanced (3 beams, 1 retry), quality (4 beams, 2 retries).",
    )
    num_beams: Optional[int] = Field(
        default=None,
        ge=1,
        le=6,
        description="Optional override for Seq2Seq beam search width.",
    )
    max_distractor_retries: Optional[int] = Field(
        default=None,
        ge=0,
        le=3,
        description="Optional override for distractor retry attempts.",
    )
    topic_query: Optional[str] = Field(
        default=None,
        max_length=200,
        description="Optional focus topic triggering Hybrid RAG retrieval (BM25 + dense MiniLM + RRF).",
    )
    retrieval_mode: Literal["hybrid", "dense", "bm25"] = Field(
        default="hybrid",
        description="Retrieval strategy used when topic_query is supplied.",
    )
    retrieval_top_k: int = Field(
        default=5,
        ge=1,
        le=15,
        description="Maximum chunks retrieved for topic-targeted RAG generation.",
    )

    @model_validator(mode="after")
    def _ensure_source_present(self) -> "GenerationRequest":
        has_docs = bool(self.document_ids)
        if not self.document_id and not has_docs and not (self.raw_text and self.raw_text.strip()):
            raise ValueError("Either 'document_id', 'document_ids', or non-empty 'raw_text' must be provided.")
        return self


class GenerationStats(BaseModel):
    """Detailed pipeline execution and quality-filtering statistics."""

    chunks_processed: int
    sentences_analyzed: int
    candidate_questions_generated: int
    total_mcqs_processed: int
    accepted_mcqs: int
    rejected_mcqs: int
    validation_rate_pct: float
    difficulty_distribution: Dict[str, int] = Field(default_factory=dict)
    rejection_reasons_summary: Dict[str, int] = Field(default_factory=dict)
    difficulty_filter_applied: str
    generation_time_seconds: float
    rag_enabled: bool = False
    topic_query: Optional[str] = None
    retrieval_mode: Optional[str] = None
    retrieved_chunks_count: int = 0
    total_indexed_chunks: int = 0


class GenerationResponse(BaseModel):
    """Response returned once a valid quiz is generated and stored."""

    quiz_id: str
    document_id: Optional[str] = None
    document_name: str
    model_id: str
    model_name: str
    requested_questions: int
    generated_count: int
    rejected_count: int
    validation_rate_pct: float
    stats: GenerationStats
    quiz_url: str
