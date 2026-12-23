"""Document validation, extraction, text analysis, and ephemeral TTL caching."""

from dataclasses import dataclass, field
from datetime import datetime, timezone
import threading
import time
from typing import Any, Dict, List, Optional
import uuid

from backend.app.core.config import BackendSettings, settings
from backend.app.core.exceptions import DocumentNotFoundError, InvalidUploadError
from backend.app.core.logging import get_backend_logger
from backend.app.utils.cleanup import purge_stale_temp_files, temporary_upload_file
from backend.app.utils.file_validation import validate_upload_content
from src.document_processing.extractor import (
    DocumentExtractionError,
    DocumentExtractor,
    EmptyDocumentError,
    UnsupportedFileFormatError,
)
from src.nlp.keyword_extractor import KeywordExtractor
from src.nlp.preprocessing import NLPPreprocessor

logger = get_backend_logger("quizgen.backend.document_service")


@dataclass
class StoredDocument:
    """In-memory extracted document text and lightweight NLP summary."""

    document_id: str
    filename: str
    file_type: str
    file_size_bytes: int
    extracted_text: str
    char_count: int
    word_count: int
    sentence_count: int
    paragraph_count: int
    keywords_preview: List[str]
    suggested_max_questions: int
    extracted_preview: str
    created_at: str
    expires_at: float
    cached_phase1_bundle: Optional[Dict[str, Any]] = field(default=None, repr=False)
    cached_rag_retriever: Optional[Any] = field(default=None, repr=False)


class DocumentService:
    """Handles upload validation, extraction via Phase 1 modules, and secure cleanup."""

    def __init__(
        self,
        app_settings: Optional[BackendSettings] = None,
        extractor: Optional[DocumentExtractor] = None,
        preprocessor: Optional[NLPPreprocessor] = None,
        keyword_extractor: Optional[KeywordExtractor] = None,
    ) -> None:
        self.settings = app_settings or settings
        self.extractor = extractor or DocumentExtractor()
        self.preprocessor = preprocessor or NLPPreprocessor(use_spacy=True)
        # Lightweight NLTK-only preprocessor keeps /documents/upload under ~0.5s
        self.fast_preprocessor = NLPPreprocessor(use_spacy=False)
        self.keyword_extractor = keyword_extractor or KeywordExtractor(top_k=10)
        self._lock = threading.RLock()
        self._documents: Dict[str, StoredDocument] = {}

    def _evict_expired_locked(self) -> None:
        now = time.time()
        expired_ids = [doc_id for doc_id, doc in self._documents.items() if doc.expires_at <= now]
        for doc_id in expired_ids:
            self._documents.pop(doc_id, None)

    def _estimate_question_limit(self, sentence_count: int, word_count: int) -> int:
        if sentence_count <= 0 or word_count < 25:
            return 1
        by_words = max(1, word_count // 30)
        by_sentences = max(1, sentence_count)
        return min(self.settings.max_questions_limit, max(3, min(by_sentences, by_words)))

    def process_upload(self, raw_filename: str, payload: bytes) -> StoredDocument:
        """Validates, temporarily writes, extracts, analyzes, and immediately deletes upload file."""
        purge_stale_temp_files(
            max_age_seconds=self.settings.document_ttl_seconds,
            base_dir=self.settings.temp_upload_dir,
        )
        safe_name, ext = validate_upload_content(
            filename=raw_filename,
            content=payload,
            max_size_bytes=self.settings.max_upload_size_bytes,
        )

        with temporary_upload_file(
            extension=ext,
            payload=payload,
            base_dir=self.settings.temp_upload_dir,
        ) as temp_path:
            try:
                extracted = self.extractor.extract(temp_path)
            except EmptyDocumentError as exc:
                raise InvalidUploadError(
                    "No readable text could be extracted from the uploaded document.",
                    status_code=422,
                    error_code="empty_document",
                ) from exc
            except UnsupportedFileFormatError as exc:
                raise InvalidUploadError(
                    str(exc),
                    status_code=400,
                    error_code="unsupported_file_format",
                ) from exc
            except DocumentExtractionError as exc:
                raise InvalidUploadError(
                    "Unable to extract readable content from the uploaded document.",
                    status_code=422,
                    error_code="extraction_failed",
                ) from exc

        cleaned_text = (extracted.text or "").strip()
        if not cleaned_text or len(cleaned_text) < 20:
            raise InvalidUploadError(
                "Extracted document text is too short or empty to generate quiz questions.",
                status_code=422,
                error_code="empty_document",
            )

        prep = self.fast_preprocessor.process_text(cleaned_text)
        raw_keywords = self.keyword_extractor.extract_keywords(
            text=prep.cleaned_text,
            method="tfidf",
            top_k=8,
            sentences=[s.cleaned for s in prep.sentences],
        )
        keywords_preview = [k.keyword for k in raw_keywords]
        word_count = len(prep.all_tokens)
        sentence_count = prep.total_sentences

        if word_count < 15 or sentence_count == 0:
            raise InvalidUploadError(
                "Uploaded document does not contain enough structured sentences for MCQ generation.",
                status_code=422,
                error_code="insufficient_content",
            )

        doc_id = uuid.uuid4().hex
        preview = " ".join(cleaned_text.split())[:360]
        if len(cleaned_text) > 360:
            preview = preview.rstrip() + "..."

        record = StoredDocument(
            document_id=doc_id,
            filename=safe_name,
            file_type=ext,
            file_size_bytes=len(payload),
            extracted_text=cleaned_text,
            char_count=len(cleaned_text),
            word_count=word_count,
            sentence_count=sentence_count,
            paragraph_count=extracted.paragraph_count,
            keywords_preview=keywords_preview,
            suggested_max_questions=self._estimate_question_limit(sentence_count, word_count),
            extracted_preview=preview,
            created_at=datetime.now(timezone.utc).isoformat(),
            expires_at=time.time() + self.settings.document_ttl_seconds,
        )

        with self._lock:
            self._evict_expired_locked()
            self._documents[doc_id] = record

        logger.info(
            "Processed uploaded document '%s' (id=%s, %d words, %d sentences).",
            safe_name,
            doc_id,
            word_count,
            sentence_count,
        )
        return record

    def get_document(self, document_id: str) -> StoredDocument:
        """Retrieves an active extracted document or raises DocumentNotFoundError."""
        with self._lock:
            self._evict_expired_locked()
            record = self._documents.get(document_id)
            if record is None:
                raise DocumentNotFoundError(document_id)
            return record

    def split_text_into_chunks(self, text: str, target_words: Optional[int] = None) -> List[str]:
        """Splits long educational texts along sentence boundaries for scalable extraction."""
        max_words = target_words or self.settings.chunk_target_words
        prep = self.preprocessor.process_text(text)
        sentences = [s.original for s in prep.sentences if s.original.strip()]
        if not sentences:
            return [text.strip()] if text.strip() else []

        chunks: List[str] = []
        current: List[str] = []
        current_words = 0

        for sent in sentences:
            sent_words = len(sent.split())
            if current and current_words + sent_words > max_words:
                chunks.append(" ".join(current))
                current = [sent]
                current_words = sent_words
            else:
                current.append(sent)
                current_words += sent_words

        if current:
            chunks.append(" ".join(current))

        return chunks or [text.strip()]

    def clear(self) -> None:
        """Clears cached extracted documents from memory."""
        with self._lock:
            self._documents.clear()
