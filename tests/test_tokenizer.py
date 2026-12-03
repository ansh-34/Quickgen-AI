"""Unit tests for Question Tokenizer module."""

import pytest
import torch

from src.question_generation.tokenizer import QuestionTokenizer


@pytest.fixture(scope="module")
def tokenizer():
    """Provides a shared QuestionTokenizer instance."""
    return QuestionTokenizer(
        max_input_length=128,
        max_target_length=32,
    )


def test_encode_single_input(tokenizer):
    """Verifies single input encoding shapes and keys."""
    encoded = tokenizer.encode_input(
        context="Supervised learning uses labeled datasets.",
        answer="labeled datasets",
        return_tensors="pt",
    )
    assert "input_ids" in encoded
    assert "attention_mask" in encoded
    assert isinstance(encoded["input_ids"], torch.Tensor)
    assert encoded["input_ids"].shape[0] == 1
    assert encoded["input_ids"].shape[1] == 128


def test_encode_batch_with_label_masking(tokenizer):
    """Verifies batch encoding and label -100 masking for CrossEntropyLoss."""
    batch_data = {
        "source_text": [
            "generate question: context: Photosynthesis creates glucose. answer: glucose",
            "generate question: context: Water is composed of hydrogen and oxygen. answer: Water",
        ],
        "target_text": [
            "What does photosynthesis create?",
            "What compound is composed of hydrogen and oxygen?",
        ],
    }

    processed = tokenizer.encode_batch(batch_data, padding="max_length")

    assert "input_ids" in processed
    assert "attention_mask" in processed
    assert "labels" in processed
    assert len(processed["input_ids"]) == 2
    assert len(processed["labels"]) == 2

    # Verify that pad positions in labels are replaced by -100
    labels_seq1 = processed["labels"][0]
    assert -100 in labels_seq1
    # Verify non-padding start tokens are valid positive IDs
    assert labels_seq1[0] >= 0


def test_decode_tokens(tokenizer):
    """Verifies decoding token IDs back to a readable string."""
    encoded = tokenizer.encode_input(
        context="DNA carries genetic information.",
        answer="DNA",
        return_tensors="pt",
    )
    decoded = tokenizer.decode(encoded["input_ids"][0])
    assert "DNA" in decoded
    assert "generate question:" in decoded


def test_batch_decode(tokenizer):
    """Verifies decoding a 2D batch of token IDs."""
    encoded = tokenizer.tokenizer(
        ["What is biology?", "What is chemistry?"],
        padding=True,
        return_tensors="pt",
    )
    decoded_list = tokenizer.batch_decode(encoded["input_ids"])
    assert len(decoded_list) == 2
    assert decoded_list[0] == "What is biology?"
    assert decoded_list[1] == "What is chemistry?"

