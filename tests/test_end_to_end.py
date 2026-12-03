"""Integration tests for the Unified Phase 1 -> Phase 2 -> Phase 3 Pipeline."""

from pathlib import Path
import json
import pytest

from src.config import ACTIVE_QG_MODEL_DIR
from src.end_to_end import QuizGenFullPipeline


def test_unified_full_pipeline_on_sample_pdf(tmp_path: Path):
    """Runs Document -> Extraction -> NLP -> T5 QG -> Answer -> Distractors -> Validation -> JSON.

    Verifies schema, real fine-tuned checkpoint execution without retraining, and Phase 1-to-Phase 3
    text and keyword propagation.
    """
    sample_pdf = Path("sample_lecture_notes.pdf")
    if not sample_pdf.exists():
        pytest.skip("sample_lecture_notes.pdf not found in project root.")

    out_json = tmp_path / "e2e_mcqs.json"
    pipeline = QuizGenFullPipeline(
        model_path=ACTIVE_QG_MODEL_DIR,
        top_k_keywords=8,
        top_n_sentences=3,
        max_distractor_retries=1,
        device="cpu",
    )
    result = pipeline.run_on_file(
        file_path=sample_pdf,
        max_questions=2,
        save_intermediate_json=False,
        save_final_json=True,
        output_path=out_json,
    )

    assert result["document_name"] == "sample_lecture_notes.pdf"
    assert result["phase1_summary"]["total_sentences"] > 0
    assert len(result["phase1_summary"]["keywords"]) > 0
    assert len(result["phase1_summary"]["noun_chunks"]) > 0
    assert result["phase2_summary"]["total_questions_generated"] == 2
    assert result["total_mcqs_processed"] == 2
    assert result["used_document_text"] is True
    assert result["used_phase1_keywords_count"] > 0
    assert len(result["mcqs"]) == 2
    assert out_json.exists()

    with open(out_json, "r", encoding="utf-8") as f:
        loaded = json.load(f)
    assert loaded["document_name"] == "sample_lecture_notes.pdf"


def test_unified_full_pipeline_on_earth_space_biology_docx(tmp_path: Path):
    """End-to-end DOCX regression test ensuring clean headings, spellings, and distractors."""
    docx_path = Path("tests/fixtures/earth_space_biology_notes.docx")
    assert docx_path.exists()

    out_json = tmp_path / "docx_e2e_mcqs.json"
    pipeline = QuizGenFullPipeline(
        model_path=ACTIVE_QG_MODEL_DIR,
        top_k_keywords=20,
        top_n_sentences=15,
        max_distractor_retries=2,
        device="cpu",
    )
    result = pipeline.run_on_file(
        file_path=docx_path,
        max_questions=None,
        save_intermediate_json=False,
        save_final_json=True,
        output_path=out_json,
    )

    assert result["document_name"] == "earth_space_biology_notes.docx"
    assert result["phase1_summary"]["important_sentences_count"] == 12
    assert result["total_mcqs_processed"] == 12
    assert result["total_validated"] >= 10

    for mcq in result["mcqs"]:
        if mcq["status"] == "validated":
            assert len(mcq["options"]) == 4
            assert len({o.lower().strip() for o in mcq["options"]}) == 4
            assert mcq["options"].count(mcq["correct_answer"]) == 1
            assert "asthenasphere" not in mcq["question"].lower()
            for opt in mcq["options"]:
                assert "lecture notes chapter" not in opt.lower()
                if opt != mcq["correct_answer"]:
                    assert opt.strip().lower() != "atomic"
        else:
            assert len(mcq["errors"]) > 0
