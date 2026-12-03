"""Document upload and extraction endpoint."""

import asyncio
from fastapi import APIRouter, Depends, File, UploadFile

from backend.app.core.exceptions import InvalidUploadError
from backend.app.dependencies.model_dependencies import get_document_service
from backend.app.schemas.upload import DocumentUploadResponse
from backend.app.services.document_service import DocumentService

router = APIRouter(prefix="/documents", tags=["Documents"])


@router.post("/upload", response_model=DocumentUploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    document_service: DocumentService = Depends(get_document_service),
) -> DocumentUploadResponse:
    """Validates and extracts text from an uploaded PDF, DOCX, PPTX, or TXT file."""
    filename = file.filename or ""
    try:
        payload = await file.read()
    finally:
        await file.close()

    if not payload:
        raise InvalidUploadError("Uploaded file is empty.", status_code=422, error_code="empty_file")

    stored = await asyncio.to_thread(document_service.process_upload, filename, payload)
    return DocumentUploadResponse(
        document_id=stored.document_id,
        filename=stored.filename,
        file_type=stored.file_type,
        file_size_bytes=stored.file_size_bytes,
        char_count=stored.char_count,
        word_count=stored.word_count,
        sentence_count=stored.sentence_count,
        paragraph_count=stored.paragraph_count,
        keywords_preview=stored.keywords_preview,
        suggested_max_questions=stored.suggested_max_questions,
        extracted_preview=stored.extracted_preview,
        created_at=stored.created_at,
    )
