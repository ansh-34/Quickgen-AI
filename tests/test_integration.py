"""Unit tests for Phase 1 to Phase 2 Integration module."""

import pytest
from unittest.mock import MagicMock

from src.question_generation.inference import GenerationResult
from src.question_generation.integration import (
    Phase1Phase2Integrator,
    QuestionContextPair,
)


@pytest.fixture
def mock_generator():
    """Provides a mocked QuestionGenerator returning deterministic questions."""
    gen = MagicMock()
    gen.generate.side_effect = lambda context, answer, **kwargs: GenerationResult(
        generated_question=f"What is {answer.lower()}?",
        context=context,
        answer=answer,
        status="success",
        metadata={"model": "MockedT5"},
    )
    return gen


@pytest.fixture
def integrator(mock_generator):
    """Provides an integrator backed by the mock generator."""
    return Phase1Phase2Integrator(generator=mock_generator)


def test_match_answers_to_sentences():
    """Verifies pairing extracted sentences with keywords and NER entities."""
    sentences = [
        {
            "sentence": "Photosynthesis produces glucose and oxygen from sunlight.",
            "score": 0.95,
            "keywords": ["glucose", "sunlight"],
        },
        {
            "sentence": "Albert Einstein developed the theory of relativity.",
            "score": 0.88,
            "keywords": ["relativity"],
        },
    ]
    keywords = ["photosynthesis", "glucose", "relativity"]
    entities = [{"text": "Albert Einstein", "label": "PERSON"}]

    pairs = Phase1Phase2Integrator.match_answers_to_sentences(
        important_sentences=sentences,
        keywords=keywords,
        entities=entities,
    )

    assert len(pairs) == 2
    assert isinstance(pairs[0], QuestionContextPair)

    # First sentence should pair with glucose
    assert pairs[0].answer in ("glucose", "sunlight", "photosynthesis")

    # Second sentence should prioritize the PERSON entity "Albert Einstein"
    assert pairs[1].answer == "Albert Einstein"
    assert pairs[1].candidate_type == "entity"


def test_generate_single_question_schema(integrator):
    """Verifies output format matches the prompt example schema."""
    result = integrator.generate_single_question(
        context="Machine learning is a subset of artificial intelligence.",
        answer="Machine learning",
    )

    assert "context" in result
    assert "answer" in result
    assert "generated_question" in result
    assert "status" in result
    assert result["status"] == "success"
    assert result["context"] == "Machine learning is a subset of artificial intelligence."
    assert result["answer"] == "Machine learning"


def test_generate_from_phase1_output(integrator):
    """Verifies structured generation from realistic Phase 1 pipeline output."""
    phase1_output = {
        "document_name": "ai_overview.txt",
        "total_sentences": 5,
        "keywords": ["neural networks", "machine learning"],
        "entities": [{"text": "Geoffrey Hinton", "label": "PERSON"}],
        "important_sentences": [
            {
                "sentence": "Neural networks are computational models inspired by biological brains.",
                "score": 0.94,
                "keywords": ["neural networks"],
            },
            {
                "sentence": "Geoffrey Hinton contributed foundational breakthroughs to deep learning.",
                "score": 0.89,
                "keywords": ["deep learning"],
            },
        ],
        "metadata": {"file_type": ".txt"},
    }

    result = integrator.generate_from_phase1_output(phase1_output)

    assert result["document_name"] == "ai_overview.txt"
    assert result["total_questions_generated"] == 2
    assert result["status"] == "success"
    assert result["keywords"] == ["neural networks", "machine learning"]
    assert "extracted_text" in result
    assert len(result["questions"]) == 2

    q1 = result["questions"][0]
    assert "context" in q1
    assert "answer" in q1
    assert "generated_question" in q1
    assert "status" in q1
    assert "sentence_score" in q1
    assert q1["status"] == "success"


def test_fallback_when_no_keywords_in_sentence():
    """Verifies that an extracted sentence without overlapping keywords still pairs an answer."""
    sentences = [
        {
            "sentence": "Robotics integrates mechanical engineering with computer science.",
            "score": 0.70,
            "keywords": [],
        }
    ]
    pairs = Phase1Phase2Integrator.match_answers_to_sentences(
        important_sentences=sentences,
        keywords=[],
        entities=[],
    )
    assert len(pairs) == 1
    assert len(pairs[0].answer) > 0


def test_prefers_complete_multiword_noun_phrases_over_unigrams():
    """Verifies multi-word technical terms beat isolated unigram fragments like 'learning'."""
    sentences = [
        {
            "sentence": "Deep learning uses artificial neural networks for computer vision systems.",
            "score": 0.90,
            "keywords": ["learning", "computer"],
        }
    ]
    pairs = Phase1Phase2Integrator.match_answers_to_sentences(
        important_sentences=sentences,
        keywords=["learning", "computer", "neural networks"],
        entities=[{"text": "Intelligence", "label": "ORG"}],  # Irrelevant/absent
        noun_chunks=["Deep learning", "artificial neural networks", "computer vision systems"],
    )
    assert len(pairs) == 1
    assert len(pairs[0].answer.split()) >= 2
    assert pairs[0].answer.lower() in {
        "deep learning",
        "artificial neural networks",
        "computer vision systems",
    }

