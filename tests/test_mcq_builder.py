"""Unit tests for MCQ Builder and Pipeline Integration module."""

import pytest
from src.mcq_generation.mcq_builder import CompleteMCQ, MCQBuilder


@pytest.fixture(scope="module")
def builder():
    """Provides an MCQBuilder instance."""
    return MCQBuilder()


def test_construct_mcq_end_to_end(builder):
    """Verifies complete construction of an MCQ matching the exact prompt format."""
    mcq = builder.construct_mcq(
        question="What is a subset of artificial intelligence that enables computer systems to learn from data?",
        context="Machine learning is a subset of artificial intelligence that enables computer systems to learn from data.",
        intended_answer="Machine learning",
    )

    assert isinstance(mcq, CompleteMCQ)
    assert mcq.status == "validated"
    assert len(mcq.options) == 4
    assert mcq.correct_answer.lower() == "machine learning"
    assert mcq.correct_answer in mcq.options
    assert mcq.difficulty in ("Easy", "Medium", "Hard")
    assert len(mcq.explanation) > 0
    assert mcq.validation_score >= 0.70
    assert mcq.options[mcq.correct_option_index] == mcq.correct_answer

    # Verify concise dictionary schema
    minimal = mcq.to_minimal_dict()
    assert set(minimal.keys()) == {
        "question", "options", "correct_answer", "difficulty", "explanation", "status"
    }


def test_construct_mcq_unsupported_answer_fails_gracefully(builder):
    """Verifies that ungrounded answers produce a rejected status with clear error messages."""
    mcq = builder.construct_mcq(
        question="What is a quantum computer?",
        context="Photosynthesis occurs in green plants using chlorophyll.",
        intended_answer="Quantum computer",  # Irrelevant to plant context
    )

    assert mcq.status == "rejected"
    assert len(mcq.errors) > 0


def test_process_phase2_output_integration(builder, tmp_path):
    """Verifies batch processing of Phase 2 structured QG output."""
    phase2_mock = {
        "document_name": "ai_notes.txt",
        "questions": [
            {
                "generated_question": "What is a subset of artificial intelligence that enables computers to learn from data?",
                "context": "Machine learning is a subset of artificial intelligence that enables computers to learn from data.",
                "answer": "Machine learning",
                "status": "success",
            }
        ],
    }

    out_file = tmp_path / "test_mcqs.json"
    result = builder.process_phase2_output(
        phase2_output=phase2_mock,
        save_output=True,
        output_path=out_file,
    )

    assert result["document_name"] == "ai_notes.txt"
    assert result["total_mcqs_processed"] == 1
    assert result["total_validated"] == 1
    assert len(result["mcqs"]) == 1
    assert out_file.exists()


def test_distractor_regeneration_retries_and_succeeds(builder, monkeypatch):
    """Verifies MCQBuilder retries distractor selection and validates after regeneration."""
    calls = {"count": 0}
    from src.mcq_generation.distractor_generator import DistractorResult

    def fake_generate_distractors(**kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            # First attempt returns insufficient distractors
            return DistractorResult(
                correct_answer=kwargs["correct_answer"],
                distractors=["Deep Learning"],
                status="insufficient_distractors",
                message="Only 1 distractor on attempt 1",
            )
        return DistractorResult(
            correct_answer=kwargs["correct_answer"],
            distractors=["Deep Learning", "Data Mining", "Natural Language Processing"],
            status="success",
            message="Recovered on retry",
        )

    monkeypatch.setattr(builder.distractor_generator, "generate_distractors", fake_generate_distractors)
    mcq = builder.construct_mcq(
        question="What subset of AI learns patterns directly from data?",
        context="Machine learning is a subset of AI that learns patterns from data.",
        intended_answer="Machine learning",
        max_retries=2,
    )

    assert calls["count"] == 2
    assert mcq.status == "validated"
    assert mcq.metadata["regeneration_attempts"] == 1


def test_phase1_to_phase3_propagation_in_builder(builder):
    """Verifies process_phase2_output consumes propagated extracted_text and keywords."""
    phase2_propagated = {
        "document_name": "biology_notes.txt",
        "extracted_text": (
            "Photosynthesis occurs in chloroplasts. "
            "Cellular respiration takes place inside mitochondria, while proteins are synthesized on ribosomes "
            "and genetic DNA is stored inside the nucleus."
        ),
        "keywords": ["mitochondria", "ribosomes", "nucleus"],
        "questions": [
            {
                "generated_question": "In which organelle does photosynthesis occur?",
                "context": "Photosynthesis occurs in chloroplasts.",
                "answer": "chloroplasts",
                "status": "success",
            }
        ],
    }

    result = builder.process_phase2_output(phase2_propagated, save_output=False)
    assert result["used_document_text"] is True
    assert result["used_phase1_keywords_count"] == 3
    assert result["total_validated"] == 1
    assert result["mcqs"][0]["status"] == "validated"

