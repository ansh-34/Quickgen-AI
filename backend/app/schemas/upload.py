"""Schemas for document upload and extracted text inspection."""

from typing import List
from pydantic import BaseModel, Field


class DocumentUploadResponse(BaseModel):
    """Response returned after validating and extracting an uploaded study document."""

    document_id: str
    filename: str
    file_type: str
    file_size_bytes: int
    char_count: int
    word_count: int
    sentence_count: int
    paragraph_count: int
    keywords_preview: List[str] = Field(default_factory=list)
    suggested_max_questions: int
    extracted_preview: str
    created_at: str
