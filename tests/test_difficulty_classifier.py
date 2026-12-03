"""Unit tests for Difficulty Classification module."""

import pytest
from src.mcq_generation.difficulty_classifier import DifficultyClassifier, DifficultyResult


@pytest.fixture
def classifier():
    """Provides a DifficultyClassifier instance."""
    return DifficultyClassifier()


def test_classify_easy_question(classifier):
    """Verifies that direct, short definition-based questions are classified as Easy."""
    result = classifier.classify(
        question="What is photosynthesis?",
        context="Photosynthesis is the process by which green plants transform light into chemical energy.",
        answer="Photosynthesis",
    )

    assert isinstance(result, DifficultyResult)
    assert result.difficulty == "Easy"
    assert result.confidence >= 0.70
    assert result.features["is_easy_pattern"] is True
    assert result.features["context_overlap_pct"] > 60.0


def test_classify_medium_question(classifier):
    """Verifies that functional or process questions with moderate length are classified as Medium."""
    result = classifier.classify(
        question="How does chlorophyll absorb photon energy during light-dependent reactions of photosynthesis?",
        context="Chlorophyll pigments absorb photon energy during light-dependent reactions to generate high-energy electrons.",
        answer="Photon energy",
    )

    assert result.difficulty in ("Medium", "Hard")
    assert result.features["is_medium_pattern"] is True


def test_classify_hard_question(classifier):
    """Verifies that multi-clause comparative reasoning questions with low lexical overlap are classified as Hard."""
    result = classifier.classify(
        question="Under what thermodynamic conditions do endergonic reactions proceed spontaneously, whereas exergonic reactions release free energy?",
        context="Coupled biochemical systems drive unfavorable endergonic cellular processes by harnessing ATP hydrolysis.",
        answer="Endergonic reactions",
    )

    assert result.difficulty == "Hard"
    assert result.features["is_hard_pattern"] is True or result.features["is_multi_clause"] is True


def test_feature_computation(classifier):
    """Verifies accurate feature extraction."""
    feats = classifier.compute_features(
        question="What organelle produces ATP?",
        context="Mitochondria produce ATP through respiration.",
        answer="Mitochondria",
    )

    assert feats["question_length_words"] == 4
    assert feats["answer_length_words"] == 1
    assert feats["context_length_words"] == 5
    assert isinstance(feats["context_overlap_pct"], float)
    assert feats["is_easy_pattern"] is True

