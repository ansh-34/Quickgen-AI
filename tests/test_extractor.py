"""Unit tests for document text extractor (PDF, DOCX, PPTX, TXT)."""

from pathlib import Path
import os
import pytest
try:
    import pymupdf as fitz
except ImportError:
    import fitz
import docx
import pptx

from src.document_processing.extractor import (
    DocumentExtractor,
    EmptyDocumentError,
    UnsupportedFileFormatError,
    extract_text_from_file,
)


@pytest.fixture
def temp_docs_dir(tmp_path: Path) -> Path:
    """Fixture providing temporary directory for test documents."""
    return tmp_path


def test_extract_txt(temp_docs_dir: Path):
    """Tests text extraction from standard plain text files."""
    txt_file = temp_docs_dir / "sample.txt"
    sample_content = "First paragraph on artificial intelligence.\n\nSecond paragraph explaining neural networks."
    txt_file.write_text(sample_content, encoding="utf-8")

    extractor = DocumentExtractor()
    doc = extractor.extract(txt_file)

    assert doc.file_name == "sample.txt"
    assert doc.file_type == ".txt"
    assert doc.paragraph_count == 2
    assert "artificial intelligence" in doc.text
    assert "neural networks" in doc.text


def test_extract_pdf(temp_docs_dir: Path):
    """Tests text extraction from PDF files using PyMuPDF."""
    pdf_file = temp_docs_dir / "sample.pdf"
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((50, 50), "Photosynthesis occurs inside chloroplasts using chlorophyll.")
    doc.save(pdf_file)
    doc.close()

    doc_extracted = extract_text_from_file(pdf_file)
    assert doc_extracted.file_name == "sample.pdf"
    assert doc_extracted.file_type == ".pdf"
    assert "Photosynthesis" in doc_extracted.text
    assert doc_extracted.metadata.get("page_count") == 1


def test_extract_docx(temp_docs_dir: Path):
    """Tests text extraction from DOCX files using python-docx."""
    docx_file = temp_docs_dir / "sample.docx"
    doc = docx.Document()
    doc.add_paragraph("Machine learning models optimize loss functions via gradient descent.")
    doc.save(docx_file)

    doc_extracted = extract_text_from_file(docx_file)
    assert doc_extracted.file_name == "sample.docx"
    assert doc_extracted.file_type == ".docx"
    assert "gradient descent" in doc_extracted.text


def test_extract_pptx(temp_docs_dir: Path):
    """Tests text extraction from PPTX presentations using python-pptx."""
    pptx_file = temp_docs_dir / "sample.pptx"
    prs = pptx.Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[0])
    slide.shapes.title.text = "Introduction to Deep Learning"
    prs.save(pptx_file)

    doc_extracted = extract_text_from_file(pptx_file)
    assert doc_extracted.file_name == "sample.pptx"
    assert doc_extracted.file_type == ".pptx"
    assert "Deep Learning" in doc_extracted.text
    assert doc_extracted.metadata.get("slide_count") == 1


def test_empty_file_handling(temp_docs_dir: Path):
    """Tests that empty documents raise EmptyDocumentError."""
    empty_file = temp_docs_dir / "empty.txt"
    empty_file.write_text("", encoding="utf-8")

    extractor = DocumentExtractor()
    with pytest.raises(EmptyDocumentError):
        extractor.extract(empty_file)


def test_unsupported_format_handling(temp_docs_dir: Path):
    """Tests that unsupported extensions raise UnsupportedFileFormatError."""
    unsupported_file = temp_docs_dir / "sample.exe"
    unsupported_file.write_text("random binary", encoding="utf-8")

    extractor = DocumentExtractor()
    with pytest.raises(UnsupportedFileFormatError):
        extractor.extract(unsupported_file)


def test_nonexistent_file():
    """Tests that a non-existent file path raises FileNotFoundError."""
    extractor = DocumentExtractor()
    with pytest.raises(FileNotFoundError):
        extractor.extract("path/to/nonexistent/file.pdf")


def test_scanned_pdf_missing_tesseract_handled_gracefully(temp_docs_dir: Path, monkeypatch):
    """Verifies scanned/image-only PDF raises informative EmptyDocumentError when OCR is unavailable."""
    scanned_pdf = temp_docs_dir / "scanned.pdf"
    doc = fitz.open()
    doc.new_page()  # Blank/image-only page with 0 extractable text
    doc.save(scanned_pdf)
    doc.close()

    monkeypatch.setattr(DocumentExtractor, "is_ocr_available", staticmethod(lambda: (False, "Tesseract binary missing")))
    extractor = DocumentExtractor()
    with pytest.raises(EmptyDocumentError) as exc_info:
        extractor.extract(scanned_pdf)
    assert "Tesseract binary missing" in str(exc_info.value)


def test_scanned_pdf_with_mocked_ocr(temp_docs_dir: Path, monkeypatch):
    """Verifies OCR rendering fallback extracts text when pytesseract is available."""
    scanned_pdf = temp_docs_dir / "scanned_ocr.pdf"
    doc = fitz.open()
    doc.new_page()  # No embedded text layer
    doc.save(scanned_pdf)
    doc.close()

    class DummyPytesseract:
        @staticmethod
        def get_tesseract_version():
            return "5.3.0"

        @staticmethod
        def image_to_string(img):
            return "Extracted via OCR from scanned lecture slide."

    import src.document_processing.extractor as ext_mod
    monkeypatch.setattr(ext_mod, "pytesseract", DummyPytesseract)
    monkeypatch.setattr(DocumentExtractor, "is_ocr_available", staticmethod(lambda: (True, None)))

    extracted = extract_text_from_file(scanned_pdf)
    assert "Extracted via OCR" in extracted.text
    assert extracted.metadata.get("ocr_used") is True
    assert extracted.metadata.get("ocr_engine") == "tesseract"


def test_docx_preserves_heading_boundaries_on_earth_space_biology():
    """Verifies DOCX extraction & NLP preprocessing preserve heading/paragraph boundaries without merging."""
    from src.nlp.preprocessing import NLPPreprocessor
    from src.nlp.sentence_extractor import SentenceExtractor

    fixture_docx = Path("tests/fixtures/earth_space_biology_notes.docx")
    assert fixture_docx.exists()

    extracted = extract_text_from_file(fixture_docx)
    assert "Natural Sciences & Astronomy Lecture Notes" in extracted.metadata.get("headings", [])
    # Headings and following chapter/prose lines must stay separated across double newlines
    assert "Natural Sciences & Astronomy Lecture Notes\n\nChapter 3:" in extracted.text

    prep = NLPPreprocessor(use_spacy=True)
    doc_prep = prep.process_text(extracted.text)
    sent_texts = [s.original for s in doc_prep.sentences]
    assert "Natural Sciences & Astronomy Lecture Notes" in sent_texts
    assert not any("Lecture Notes Chapter" in ch for ch in doc_prep.all_noun_chunks)

    extractor = SentenceExtractor(default_top_n=15)
    salient = extractor.extract_important_sentences(
        text=doc_prep.cleaned_text,
        sentences=doc_prep.sentences,
        top_n=15,
    )
    salient_texts = [s.sentence for s in salient]
    assert len(salient_texts) == 12
    assert not any("Lecture Notes" in s or "Chapter 3:" in s or "Page 1 of 4" in s for s in salient_texts)
