"""Unit tests for Question Data Preparation and Formatting module."""

from pathlib import Path
import pytest
import pandas as pd

from src.question_generation.data_preparation import (
    PreparedExample,
    QuestionDataPreparator,
)


@pytest.fixture
def preparator(tmp_path):
    """Provides a QuestionDataPreparator instance with temporary output directory."""
    return QuestionDataPreparator(output_dir=tmp_path)


def test_input_formatting():
    """Verifies T5 prompt prefix formatting."""
    context = "Photosynthesis takes place in chloroplasts."
    answer = "chloroplasts"
    formatted = QuestionDataPreparator.format_input(context, answer)
    assert formatted == "generate question: context: Photosynthesis takes place in chloroplasts. answer: chloroplasts"


def test_target_formatting():
    """Verifies target question whitespace cleaning."""
    raw_q = "  What   organelle handles photosynthesis?  \n"
    formatted = QuestionDataPreparator.format_target(raw_q)
    assert formatted == "What organelle handles photosynthesis?"


def test_is_valid_record(preparator):
    """Tests validation filtering on valid and invalid records."""
    # Valid
    valid, reason = preparator.is_valid_record(
        context="A valid long scientific context passage.",
        answer="science",
        question="What is this topic about?",
    )
    assert valid is True
    assert reason == "valid"

    # Missing context
    valid, reason = preparator.is_valid_record("", "answer", "What is the question?")
    assert valid is False
    assert reason == "short_context"

    # Missing answer
    valid, reason = preparator.is_valid_record("A valid long scientific context passage.", "", "What is this?")
    assert valid is False
    assert reason == "short_answer"

    # None values
    valid, reason = preparator.is_valid_record(None, "answer", "question")
    assert valid is False
    assert reason == "missing_context"


def test_prepare_split_filtering_and_deduplication(preparator):
    """Verifies deduplication and invalid filtering within a split."""
    sample_records = [
        # Valid 1
        {
            "support": "Mitochondria produce ATP through oxidative phosphorylation.",
            "correct_answer": "ATP",
            "question": "What molecule do mitochondria produce?",
        },
        # Duplicate of Valid 1
        {
            "support": "Mitochondria produce ATP through oxidative phosphorylation.",
            "correct_answer": "ATP",
            "question": "What molecule do mitochondria produce?",
        },
        # Invalid: empty support
        {
            "support": "",
            "correct_answer": "Chlorophyll",
            "question": "What pigment absorbs light?",
        },
        # Valid 2
        {
            "support": "Earth is the third planet from the Sun in our solar system.",
            "correct_answer": "Earth",
            "question": "What is the third planet from the Sun?",
        },
    ]

    examples, stats = preparator.prepare_split(sample_records, split_name="test_split")

    assert len(examples) == 2
    assert stats["initial_records"] == 4
    assert stats["valid_records"] == 2
    assert stats["filtered_missing_or_short"] == 1
    assert stats["filtered_duplicates"] == 1

    assert isinstance(examples[0], PreparedExample)
    assert examples[0].answer in ("ATP", "Earth")


def test_save_and_load_split(tmp_path):
    """Tests saving and loading prepared splits."""
    prep = QuestionDataPreparator(output_dir=tmp_path)
    sample_records = [
        {
            "support": "Gravity keeps planets in orbit around the Sun.",
            "correct_answer": "Gravity",
            "question": "What force keeps planets in orbit?",
        }
    ]
    examples, _ = prep.prepare_split(sample_records, split_name="custom")
    json_path = tmp_path / "custom_prepared.json"

    import json
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump([ex.to_dict() for ex in examples], f)

    loaded_df = prep.load_prepared_split("custom", as_dataset=False)
    assert len(loaded_df) == 1
    assert loaded_df.iloc[0]["answer"] == "Gravity"

