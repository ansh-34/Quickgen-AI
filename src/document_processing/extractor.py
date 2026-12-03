"""Document text extraction module for QuizGen AI.

Supports extracting clean, readable text from multiple document formats:
- PDF (.pdf) using PyMuPDF (fitz)
- Word documents (.docx) using python-docx
- PowerPoint presentations (.pptx) using python-pptx
- Plain text (.txt) using standard Python file I/O

Preserves paragraph and sentence boundaries, detects empty files, and
handles unsupported file types and extraction errors gracefully.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union
import io
import os
import shutil

try:
    import pymupdf as fitz
except ImportError:
    try:
        import fitz
    except ImportError:
        fitz = None

try:
    import pytesseract
except ImportError:
    pytesseract = None

try:
    from PIL import Image
except ImportError:
    Image = None

try:
    import docx
except ImportError:
    docx = None

try:
    import pptx
except ImportError:
    pptx = None

from src.config import SUPPORTED_EXTENSIONS, get_logger

logger = get_logger("DocumentExtractor")


class DocumentExtractionError(Exception):
    """Raised when text extraction fails from a document."""
    pass


class UnsupportedFileFormatError(DocumentExtractionError):
    """Raised when the document file format is unsupported."""
    pass


class EmptyDocumentError(DocumentExtractionError):
    """Raised when an input document contains no readable text."""
    pass


@dataclass
class ExtractedDocument:
    """Represents the standardized result of document text extraction.

    Attributes:
        file_path: The absolute path to the extracted file.
        file_name: The base name of the file including extension.
        file_type: Extension of the file (.pdf, .docx, .pptx, .txt).
        text: The complete readable extracted text.
        paragraphs: List of individual paragraph strings.
        paragraph_count: Total count of non-empty paragraphs.
        metadata: Additional details (e.g., page/slide count, character count).
    """
    file_path: str
    file_name: str
    file_type: str
    text: str
    paragraphs: List[str] = field(default_factory=list)
    paragraph_count: int = 0
    metadata: Dict[str, Union[int, str]] = field(default_factory=dict)


class DocumentExtractor:
    """Reusable multi-format document text extractor."""

    def __init__(self, preserve_paragraphs: bool = True) -> None:
        """Initializes the extractor.

        Args:
            preserve_paragraphs: Whether to preserve paragraph separation.
        """
        self.preserve_paragraphs = preserve_paragraphs

    def extract(self, file_path: Union[str, Path]) -> ExtractedDocument:
        """Extracts text from a given document path based on its file extension.

        Args:
            file_path: Absolute or relative path to the file.

        Returns:
            ExtractedDocument containing standardized extraction results.

        Raises:
            FileNotFoundError: If the target file does not exist.
            UnsupportedFileFormatError: If the extension is not supported.
            EmptyDocumentError: If the file exists but contains no text.
            DocumentExtractionError: If an error occurs during parsing.
        """
        path = Path(file_path).resolve()

        if not path.exists():
            logger.error("File not found: %s", path)
            raise FileNotFoundError(f"File does not exist: {path}")

        if not path.is_file():
            logger.error("Path is not a regular file: %s", path)
            raise DocumentExtractionError(f"Path is not a file: {path}")

        ext = path.suffix.lower()
        if ext not in SUPPORTED_EXTENSIONS:
            logger.error("Unsupported file extension: %s", ext)
            raise UnsupportedFileFormatError(
                f"Unsupported file format '{ext}'. Supported formats are: {sorted(SUPPORTED_EXTENSIONS)}"
            )

        logger.info("Extracting text from '%s' (%s)", path.name, ext)

        try:
            if ext == ".txt":
                paragraphs, metadata = self._extract_txt(path)
            elif ext == ".pdf":
                paragraphs, metadata = self._extract_pdf(path)
            elif ext == ".docx":
                paragraphs, metadata = self._extract_docx(path)
            elif ext == ".pptx":
                paragraphs, metadata = self._extract_pptx(path)
            else:
                raise UnsupportedFileFormatError(f"No extractor implemented for {ext}")
        except (UnsupportedFileFormatError, EmptyDocumentError, FileNotFoundError):
            raise
        except Exception as exc:
            logger.exception("Failed extracting text from %s: %s", path.name, str(exc))
            raise DocumentExtractionError(
                f"Failed to extract text from {path.name}: {exc}"
            ) from exc

        # Clean and filter non-empty paragraphs
        cleaned_paragraphs = [p.strip() for p in paragraphs if p and p.strip()]

        if not cleaned_paragraphs:
            logger.warning("Extracted document '%s' is empty.", path.name)
            ocr_note = ""
            if ext == ".pdf" and metadata.get("ocr_attempted") and not metadata.get("ocr_available", False):
                ocr_note = (
                    f" Scanned PDF OCR fallback unavailable: "
                    f"{metadata.get('ocr_error', 'Tesseract OCR is not installed')}."
                )
            raise EmptyDocumentError(
                f"The document '{path.name}' contains no readable text.{ocr_note}"
            )

        combined_text = "\n\n".join(cleaned_paragraphs)
        metadata["char_count"] = len(combined_text)
        metadata["word_count"] = len(combined_text.split())

        return ExtractedDocument(
            file_path=str(path),
            file_name=path.name,
            file_type=ext,
            text=combined_text,
            paragraphs=cleaned_paragraphs,
            paragraph_count=len(cleaned_paragraphs),
            metadata=metadata,
        )

    def _extract_txt(self, path: Path) -> tuple[List[str], Dict[str, Union[int, str]]]:
        """Extracts text from a plain text file using UTF-8 with fallback encodings."""
        encodings = ["utf-8", "utf-8-sig", "latin-1", "cp1252"]
        content: Optional[str] = None
        used_encoding = "utf-8"

        for enc in encodings:
            try:
                with open(path, "r", encoding=enc) as f:
                    content = f.read()
                used_encoding = enc
                break
            except UnicodeDecodeError:
                continue

        if content is None:
            raise DocumentExtractionError(f"Could not decode text file {path.name} with standard encodings.")

        # Split paragraphs by double newline, or single newline if double newline isn't present
        raw_paras = content.split("\n\n")
        if len(raw_paras) == 1 and "\n" in content:
            # Single newline separation
            raw_paras = content.splitlines()

        metadata: Dict[str, Union[int, str]] = {
            "encoding": used_encoding,
            "raw_size_bytes": os.path.getsize(path),
        }
        return raw_paras, metadata

    @staticmethod
    def is_ocr_available() -> Tuple[bool, Optional[str]]:
        """Checks whether pytesseract, Pillow, and a Tesseract binary are available."""
        if pytesseract is None or Image is None:
            return False, "pytesseract or Pillow Python package is not installed"
        try:
            pytesseract.get_tesseract_version()
            return True, None
        except Exception:
            if shutil.which("tesseract") is None:
                return False, "Tesseract OCR binary is not installed or not on PATH"
            return False, "Tesseract OCR failed version check"

    def _extract_pdf_via_ocr(self, doc) -> Tuple[List[str], Dict[str, Union[int, str, bool]]]:
        """Attempts OCR extraction on rendered PDF pages for scanned/image-only PDFs."""
        available, reason = self.is_ocr_available()
        if not available:
            logger.warning("Scanned PDF detected, but OCR fallback is unavailable: %s", reason)
            return [], {
                "ocr_attempted": True,
                "ocr_used": False,
                "ocr_available": False,
                "ocr_error": reason or "OCR unavailable",
            }

        ocr_paragraphs: List[str] = []
        for page_index in range(len(doc)):
            page = doc[page_index]
            pix = page.get_pixmap(dpi=200)
            img_bytes = pix.tobytes("png")
            with Image.open(io.BytesIO(img_bytes)) as img:
                ocr_text = pytesseract.image_to_string(img)
            if ocr_text and ocr_text.strip():
                blocks = [b.strip() for b in ocr_text.split("\n\n") if b.strip()]
                ocr_paragraphs.extend(blocks)

        return ocr_paragraphs, {
            "ocr_attempted": True,
            "ocr_used": bool(ocr_paragraphs),
            "ocr_available": True,
            "ocr_engine": "tesseract",
        }

    def _extract_pdf(self, path: Path) -> tuple[List[str], Dict[str, Union[int, str, bool]]]:
        """Extracts text from a PDF file using PyMuPDF (fitz), with optional OCR fallback."""
        if fitz is None:
            raise DocumentExtractionError(
                "PyMuPDF is not installed. Run 'pip install pymupdf' to enable PDF extraction."
            )

        paragraphs: List[str] = []
        doc = fitz.open(path)
        page_count = len(doc)
        metadata: Dict[str, Union[int, str, bool]] = {
            "page_count": page_count,
            "ocr_used": False,
        }

        try:
            for page_index in range(page_count):
                page = doc[page_index]
                text = page.get_text("text")
                if text:
                    # Split page blocks / double-newlines to preserve structure
                    blocks = [b.strip() for b in text.split("\n\n") if b.strip()]
                    paragraphs.extend(blocks)

            # Scanned PDF fallback: only trigger OCR when regular text extraction yields nothing
            if not paragraphs and page_count > 0:
                logger.info("No extractable text found in '%s'; attempting OCR fallback...", path.name)
                ocr_paragraphs, ocr_meta = self._extract_pdf_via_ocr(doc)
                paragraphs.extend(ocr_paragraphs)
                metadata.update(ocr_meta)
        finally:
            doc.close()

        return paragraphs, metadata

    def _extract_docx(self, path: Path) -> tuple[List[str], Dict[str, Union[int, str, List[str]]]]:
        """Extracts text from a Word document using python-docx while preserving heading boundaries."""
        if docx is None:
            raise DocumentExtractionError(
                "python-docx is not installed. Run 'pip install python-docx' to enable DOCX extraction."
            )

        doc = docx.Document(path)
        paragraphs: List[str] = []
        headings: List[str] = []

        # Extract regular paragraphs with explicit style-aware heading separation
        for p in doc.paragraphs:
            text = " ".join(p.text.split()).strip()
            if not text:
                continue
            style_name = (getattr(getattr(p, "style", None), "name", "") or "").lower()
            is_heading = any(k in style_name for k in ("heading", "title", "subtitle"))
            if is_heading:
                headings.append(text)
            paragraphs.append(text)

        # Also extract text from tables
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    paragraphs.append(row_text)

        metadata: Dict[str, Union[int, str, List[str]]] = {
            "table_count": len(doc.tables),
            "doc_paragraph_count": len(doc.paragraphs),
            "headings": headings,
            "heading_count": len(headings),
        }
        return paragraphs, metadata

    def _extract_pptx(self, path: Path) -> tuple[List[str], Dict[str, Union[int, str]]]:
        """Extracts text from a PowerPoint presentation using python-pptx."""
        if pptx is None:
            raise DocumentExtractionError(
                "python-pptx is not installed. Run 'pip install python-pptx' to enable PPTX extraction."
            )

        prs = pptx.Presentation(path)
        paragraphs: List[str] = []
        slide_count = len(prs.slides)

        for slide in prs.slides:
            slide_texts: List[str] = []
            for shape in slide.shapes:
                if shape.has_text_frame:
                    for para in shape.text_frame.paragraphs:
                        text = para.text.strip()
                        if text:
                            slide_texts.append(text)
                elif shape.has_table:
                    for row in shape.table.rows:
                        row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                        if row_text:
                            slide_texts.append(row_text)
            if slide_texts:
                paragraphs.append("\n".join(slide_texts))

        metadata: Dict[str, Union[int, str]] = {
            "slide_count": slide_count,
        }
        return paragraphs, metadata


def extract_text_from_file(file_path: Union[str, Path]) -> ExtractedDocument:
    """Convenience helper function to extract text from a file.

    Args:
        file_path: Path to the target document.

    Returns:
        ExtractedDocument object.
    """
    extractor = DocumentExtractor()
    return extractor.extract(file_path)
