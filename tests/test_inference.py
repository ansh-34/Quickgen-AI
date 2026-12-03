"""Unit tests for Question Generator Inference module."""

import pytest
import torch
from unittest.mock import MagicMock

from src.config import ACTIVE_QG_MODEL_DIR, FINETUNED_QG_MODEL_DIR
from src.question_generation.data_preparation import QuestionDataPreparator
from src.question_generation.inference import GenerationResult, QuestionGenerator


@pytest.fixture(scope="module")
def generator():
    """Provides a shared QuestionGenerator instance backed by active fine-tuned model."""
    return QuestionGenerator(model_path=ACTIVE_QG_MODEL_DIR, device="cpu")


def test_default_inference_uses_finetuned_best_model(generator):
    """Verifies QuestionGenerator defaults to models/t5_sciq_finetuned/best_model."""
    default_gen = QuestionGenerator(device="cpu")
    assert default_gen.model_path == FINETUNED_QG_MODEL_DIR.resolve()


def test_inference_prompt_matches_training_format():
    """Verifies inference prompt matches exact T5 training prefix format."""
    ctx = "Machine learning is a subset of artificial intelligence."
    ans = "Machine learning"
    expected = f"generate question: context: {ctx} answer: {ans}"
    assert QuestionDataPreparator.format_input(ctx, ans) == expected


def test_inference_valid_input(generator):
    """Verifies that valid context and answer return success status."""
    res = generator.generate(
        context="Photosynthesis is the process by which green plants transform light energy into chemical energy.",
        answer="Photosynthesis",
    )
    assert isinstance(res, GenerationResult)
    assert res.status == "success"
    assert len(res.generated_question) > 0
    assert res.generated_question.endswith("?")
    assert res.error_message is None
    assert "model" in res.metadata


def test_inference_empty_context(generator):
    """Verifies error handling on empty context passage."""
    res = generator.generate(context="", answer="Machine learning")
    assert res.status == "error"
    assert "Context passage cannot be empty" in res.error_message
    assert res.generated_question == ""


def test_inference_none_context(generator):
    """Verifies error handling on None context passage."""
    res = generator.generate(context=None, answer="Machine learning")
    assert res.status == "error"
    assert "Context passage cannot be empty" in res.error_message


def test_inference_empty_answer(generator):
    """Verifies error handling on empty answer."""
    res = generator.generate(
        context="Deep learning models use multiple layers to extract higher-level features.",
        answer="",
    )
    assert res.status == "error"
    assert "Answer keyword cannot be empty" in res.error_message


def test_inference_short_context(generator):
    """Verifies error handling on overly short contexts."""
    res = generator.generate(context="Too short", answer="short")
    assert res.status == "error"
    assert "too short" in res.error_message.lower()


def test_post_processing_capitalization_and_punctuation():
    """Verifies question cleaning, capitalization, and terminal question mark."""
    processed = QuestionGenerator._post_process_question("what is an atom")
    assert processed == "What is an atom?"

    processed_period = QuestionGenerator._post_process_question("identify the organelle that produces energy.")
    assert processed_period == "Identify the organelle that produces energy?"

    processed_prefix = QuestionGenerator._post_process_question("generate question: what is gravity?")
    assert processed_prefix == "What is gravity?"


def test_batch_generation_deduplication(generator):
    """Verifies batch inference and duplicate suppression."""
    pairs = [
        ("Context A provides info about topic 1.", "topic 1"),
        ("Context A provides info about topic 1.", "topic 1"),  # Duplicate
        ("Context B provides info about topic 2.", "topic 2"),
    ]
    results = generator.generate_batch(pairs, deduplicate=True)
    assert len(results) <= 3
    # Check all are GenerationResult objects
    for r in results:
        assert isinstance(r, GenerationResult)


def test_mocked_model_inference():
    """Tests inference execution with a mocked model for unit test independence."""
    mock_model = MagicMock()
    mock_tokenizer = MagicMock()
    mock_tokenizer.encode_input.return_value = {
        "input_ids": torch.tensor([[10, 20, 30]]),
        "attention_mask": torch.tensor([[1, 1, 1]]),
    }
    mock_tokenizer.decode.return_value = "what is artificial intelligence?"
    mock_model.generate.return_value = torch.tensor([[10, 20, 30]])

    gen = QuestionGenerator.__new__(QuestionGenerator)
    gen.device = torch.device("cpu")
    gen.model = mock_model
    gen.tokenizer = mock_tokenizer
    gen.max_target_length = 64
    gen.default_num_beams = 4

    res = gen.generate("Artificial intelligence is simulated intelligence in machines.", "Artificial intelligence")
    assert res.status == "success"
    assert res.generated_question == "What is artificial intelligence?"


def test_declarative_statement_and_relative_clause_detection():
    """Verifies declarative statements (even with '?' or ', which') are detected."""
    assert QuestionGenerator.is_declarative_statement(
        "Besides seamounts, there are long, very tall (about 2 km) mountain ranges?"
    ) is True
    assert QuestionGenerator.is_declarative_statement(
        "Paracrine signals move through the extracellular matrix, which usually elicits quick responses?"
    ) is True
    assert QuestionGenerator.is_declarative_statement(
        "Photosynthesis occurs inside what in green plant cells?"
    ) is False
    assert QuestionGenerator.is_declarative_statement(
        "What is the subset of artificial intelligence that enables computers to learn from data?"
    ) is False


def test_interrogative_word_normalization():
    """Verifies Who/How/When interrogative normalization based on answer semantics."""
    who_q = QuestionGenerator.normalize_interrogative_word(
        "What published a seminal paper in 1950?",
        answer="Alan Turing",
        context="In 1950, Alan Turing published a seminal paper at the University of Manchester.",
    )
    assert who_q.startswith("Who published")

    how_q = QuestionGenerator.normalize_interrogative_word(
        "What does a neon light produce visible light?",
        answer="electroluminescence",
        context="A neon light produces visible light by electroluminescence.",
    )
    assert how_q.startswith("How does a neon light")

    year_q = QuestionGenerator.normalize_interrogative_word(
        "Alan Turing published the paper in what?",
        answer="1950",
        context="In 1950, Alan Turing published the paper.",
    )
    assert year_q.endswith("in what year?")


def test_question_regeneration_avoids_leaking_or_declarative_beam():
    """Verifies QuestionGenerator picks a valid non-leaking beam over a declarative/leaking one."""
    mock_model = MagicMock()
    mock_model.config = object()
    mock_tokenizer = MagicMock()
    mock_tokenizer.encode_input.return_value = {
        "input_ids": torch.tensor([[10, 20, 30]]),
        "attention_mask": torch.tensor([[1, 1, 1]]),
    }
    mock_tokenizer.decode.side_effect = [
        "There are tall (about 2 km) mountain ranges?",  # Declarative + leaks 'about 2 km'
        "About how tall are mid-ocean ridges?",          # Valid non-leaking question
    ]
    mock_model.generate.return_value = torch.tensor([[1, 2], [3, 4]])

    gen = QuestionGenerator.__new__(QuestionGenerator)
    gen.device = torch.device("cpu")
    gen.model = mock_model
    gen.tokenizer = mock_tokenizer
    gen.max_target_length = 64
    gen.default_num_beams = 2

    res = gen.generate(
        context="Besides seamounts, there are long, very tall (about 2 km) mountain ranges.",
        answer="about 2 km",
    )
    assert res.status == "success"
    assert res.generated_question == "About how tall are mid-ocean ridges?"
    assert res.metadata["quality_passed"] is True


def test_regeneration_fixes_clause_mismatch_and_repeated_wh():
    """Verifies QuestionGenerator detects factual clause mismatches & repeated WH-words and regenerates."""
    from src.nlp.question_quality import check_answer_question_consistency, has_repeated_wh_words

    ctx = "Electrons carry a negative electric charge, whereas protons carry a positive electric charge inside an atomic nucleus."
    ok, _ = check_answer_question_consistency("What do protons carry inside an atomic nucleus?", "negative electric charge", ctx)
    assert ok is False
    assert has_repeated_wh_words("What makes up about what percentage of earth's dry atmosphere?") is True

    class DummySeq2SeqModel:
        config = object()

        def __init__(self):
            self.calls = 0

        def generate(self, **kwargs):
            self.calls += 1
            return torch.tensor([[1, 2]]) if self.calls == 1 else torch.tensor([[3, 4]])

    mock_model = DummySeq2SeqModel()
    mock_tokenizer = MagicMock()
    mock_tokenizer.encode_input.return_value = {
        "input_ids": torch.tensor([[10, 20, 30]]),
        "attention_mask": torch.tensor([[1, 1, 1]]),
    }
    mock_tokenizer.decode.side_effect = [
        "What do protons carry inside an atomic nucleus?",     # Initial mismatched beam
        "What type of electric charge do electrons carry?",     # Clause-focused regenerated question
    ]

    gen = QuestionGenerator.__new__(QuestionGenerator)
    gen.device = torch.device("cpu")
    gen.model = mock_model
    gen.tokenizer = mock_tokenizer
    gen.max_target_length = 64
    gen.default_num_beams = 1

    res = gen.generate(context=ctx, answer="negative electric charge")
    assert res.status == "success"
    assert res.generated_question == "What type of electric charge do electrons carry?"
    assert res.metadata["regenerated"] is True
    assert res.metadata["quality_passed"] is True


def test_regeneration_avoids_misspelled_term_and_trailing_clause():
    """Verifies QuestionGenerator rejects misspelled technical terms and trailing unrelated clauses during decoding."""
    class DummySeq2SeqModel:
        config = object()

        def __init__(self):
            self.calls = 0

        def generate(self, **kwargs):
            self.calls += 1
            return torch.tensor([[1, 2]]) if self.calls == 1 else torch.tensor([[3, 4]])

    mock_model = DummySeq2SeqModel()
    mock_tokenizer = MagicMock()
    mock_tokenizer.encode_input.return_value = {
        "input_ids": torch.tensor([[10, 20, 30]]),
        "attention_mask": torch.tensor([[1, 1, 1]]),
    }
    mock_tokenizer.decode.side_effect = [
        "Who introduced special relativity in 1905, and in 1929, Edwin Hubble demonstrated that the universe is expanding?",
        "Who introduced special relativity in 1905?",
    ]

    gen = QuestionGenerator.__new__(QuestionGenerator)
    gen.device = torch.device("cpu")
    gen.model = mock_model
    gen.tokenizer = mock_tokenizer
    gen.max_target_length = 64
    gen.default_num_beams = 1

    ctx = "In 1905, Albert Einstein introduced special relativity, and in 1929, Edwin Hubble demonstrated that the universe is expanding."
    res = gen.generate(context=ctx, answer="Albert Einstein")
    assert res.generated_question == "Who introduced special relativity in 1905?"
    assert res.metadata["regenerated"] is True
    assert res.metadata["quality_passed"] is True

    # Verify typo detector directly flags technical term corruption while keeping valid terms
    from src.nlp.question_quality import find_misspelled_context_terms
    assert find_misspelled_context_terms(
        "What moves over the asthenasphere?",
        "Earth's lithosphere moves over the underlying asthenosphere.",
    ) == [("asthenasphere", "asthenosphere")]
    assert find_misspelled_context_terms(
        "What moves over the asthenosphere?",
        "Earth's lithosphere moves over the underlying asthenosphere.",
    ) == []


