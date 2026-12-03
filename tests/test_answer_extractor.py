"""Unit tests for Answer Extraction & Context Grounding module."""

import pytest
from src.mcq_generation.answer_extractor import AnswerExtractor, AnswerExtractionResult


@pytest.fixture(scope="module")
def extractor():
    """Provides a shared AnswerExtractor instance."""
    return AnswerExtractor()


def test_extract_candidates_from_context(extractor):
    """Verifies that noun phrases, entities, and nouns are extracted as candidates."""
    context = (
        "Albert Einstein developed the theory of general relativity in 1915, "
        "which revolutionized modern physics and gravitation."
    )
    candidates = extractor.extract_candidates_from_context(
        context=context,
        external_keywords=["general relativity", "physics"],
    )

    assert len(candidates) > 0
    cand_texts = [c.text.lower() for c in candidates]

    # Should detect named entity
    assert any("einstein" in c for c in cand_texts)
    # Should detect technical concepts
    assert any("theory" in c or "relativity" in c or "physics" in c for c in cand_texts)


def test_answer_grounded_in_context(extractor):
    """Verifies grounding checks against context."""
    context = "Photosynthesis takes place in chloroplasts containing green chlorophyll."

    # Valid grounded answer
    is_grounded, msg = extractor.is_answer_grounded_in_context("chloroplasts", context)
    assert is_grounded is True

    # Valid morphological variant (singular vs plural)
    is_grounded_sing, _ = extractor.is_answer_grounded_in_context("chloroplast", context)
    assert is_grounded_sing is True

    # Invalid ungrounded answer
    is_ungrounded, unground_msg = extractor.is_answer_grounded_in_context("mitochondria", context)
    assert is_ungrounded is False
    assert "cannot be grounded" in unground_msg


def test_extract_and_validate_answer_success(extractor):
    """Verifies complete answer extraction output schema when answer is valid."""
    result = extractor.extract_and_validate_answer(
        question="What organelle carries out photosynthesis?",
        context="Photosynthesis takes place in chloroplasts inside plant cells.",
        intended_answer="chloroplasts",
    )

    assert isinstance(result, AnswerExtractionResult)
    assert result.is_answer_valid is True
    assert result.answer.lower() == "chloroplasts"
    assert len(result.answer_candidates) > 0
    assert "chloroplasts" in [c.lower() for c in result.answer_candidates]


def test_reject_ungrounded_intended_answer(extractor):
    """Verifies that an answer hallucinated or absent from context is rejected or remapped."""
    result = extractor.extract_and_validate_answer(
        question="What powers cellular activities?",
        context="Plant cells use sunlight to produce carbohydrates.",
        intended_answer="nuclear fission",  # Not in context
    )

    # Nuclear fission cannot be grounded in plant cell context
    assert result.answer != "nuclear fission" or not result.is_answer_valid


def test_reject_identical_question_and_answer(extractor):
    """Verifies that an answer identical to the question is rejected."""
    result = extractor.extract_and_validate_answer(
        question="Gravity",
        context="Gravity pulls objects toward Earth.",
        intended_answer="Gravity",
    )
    assert result.is_answer_valid is False
    assert "identical" in result.validation_reason.lower()


def test_prefers_complete_technical_phrases_over_fragments(extractor):
    """Verifies complete noun phrases are ranked before isolated unigram fragments."""
    context = "Convolutional neural networks enable modern computer vision systems and artificial intelligence."
    candidates = extractor.extract_candidates_from_context(
        context=context,
        external_keywords=["vision", "intelligence", "computer"],
    )
    cand_texts_lower = [c.text.lower() for c in candidates]
    assert any("artificial intelligence" in c or "computer vision systems" in c or "neural networks" in c for c in cand_texts_lower)
    # Isolated subsumed unigrams should not outrank the full multi-word phrases
    assert "vision" not in cand_texts_lower[:3]
    assert "intelligence" not in cand_texts_lower[:3]

