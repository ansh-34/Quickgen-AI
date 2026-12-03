"""Unit tests for MCQ Validation module."""

import pytest
from src.mcq_generation.mcq_validator import MCQValidator, ValidationResult


@pytest.fixture
def validator():
    """Provides an MCQValidator instance."""
    return MCQValidator(min_score_threshold=0.70)


def test_valid_mcq(validator):
    """Verifies that a well-formed, fully grounded MCQ passes validation."""
    result = validator.validate_mcq(
        question="What organelle carries out photosynthesis in plant cells?",
        options=["Chloroplast", "Mitochondria", "Ribosome", "Nucleus"],
        correct_answer="Chloroplast",
        context="Photosynthesis occurs inside the chloroplast of green plant cells.",
    )

    assert isinstance(result, ValidationResult)
    assert result.is_valid is True
    assert result.validation_score >= 0.70
    assert len(result.errors) == 0


def test_invalid_option_count(validator):
    """Verifies rejection when options count is not exactly 4."""
    result = validator.validate_mcq(
        question="What is the chemical symbol for gold?",
        options=["Au", "Ag", "Fe"],  # Only 3 options
        correct_answer="Au",
        context="The chemical symbol for gold is Au in the periodic table.",
    )

    assert result.is_valid is False
    assert any("exactly 4 options" in err for err in result.errors)


def test_duplicate_options_rejection(validator):
    """Verifies rejection when duplicate or case-insensitive collisions exist."""
    result = validator.validate_mcq(
        question="What is the capital of France?",
        options=["Paris", "London", "Berlin", "paris"],  # Case duplicate
        correct_answer="Paris",
        context="Paris is the capital of France.",
    )

    assert result.is_valid is False
    assert any("duplicates" in err for err in result.errors)


def test_correct_answer_missing_from_options(validator):
    """Verifies rejection when correct answer is absent from the choices."""
    result = validator.validate_mcq(
        question="What planet is closest to the Sun?",
        options=["Venus", "Earth", "Mars", "Jupiter"],  # Mercury is missing
        correct_answer="Mercury",
        context="Mercury is the closest planet to the Sun.",
    )

    assert result.is_valid is False
    assert any("not present in the options" in err for err in result.errors)


def test_ungrounded_answer_rejection(validator):
    """Verifies rejection when the correct answer cannot be grounded in context."""
    result = validator.validate_mcq(
        question="What is the hardest mineral?",
        options=["Diamond", "Quartz", "Topaz", "Talc"],
        correct_answer="Diamond",
        context="Granite is an igneous rock formed from cooling magma.",  # Completely irrelevant context
    )

    assert result.is_valid is False
    assert any("not supported by the context" in err for err in result.errors)


def test_empty_question_rejection(validator):
    """Verifies rejection on empty or fragmented question."""
    result = validator.validate_mcq(
        question="",
        options=["A", "B", "C", "D"],
        correct_answer="A",
        context="A is a letter in the alphabet.",
    )

    assert result.is_valid is False
    assert any("Question stem is empty" in err for err in result.errors)


def test_synonym_distractor_rejected_as_error(validator):
    """Verifies WordNet synonyms of the correct answer produce validation errors, not mere warnings."""
    result = validator.validate_mcq(
        question="Which vehicle runs on four wheels?",
        options=["Car", "Automobile", "Bicycle", "Train"],  # Car & Automobile are synonyms
        correct_answer="Car",
        context="A car is a wheeled motor vehicle used for transportation.",
    )

    assert result.is_valid is False
    assert any("equivalent" in err.lower() or "synonym" in err.lower() for err in result.errors)


def test_answer_leakage_in_question_rejected(validator):
    """Verifies answer leakage inside the question stem is rejected as an error."""
    result = validator.validate_mcq(
        question="What biological process is called photosynthesis in green plants?",
        options=["Photosynthesis", "Respiration", "Fermentation", "Transpiration"],
        correct_answer="Photosynthesis",
        context="Photosynthesis converts light energy into chemical energy in green plants.",
    )

    assert result.is_valid is False
    assert any("leaks" in err.lower() for err in result.errors)


def test_declarative_fragment_rejected(validator):
    """Verifies non-question declarative fragments (with or without '?') are rejected."""
    result = validator.validate_mcq(
        question="Plant hormones control cellular processes",
        options=["Auxin", "Chlorophyll", "Cellulose", "Glucose"],
        correct_answer="Auxin",
        context="Auxin is one of the primary plant hormones controlling growth.",
    )

    assert result.is_valid is False
    assert any("declarative" in err.lower() or "malformed" in err.lower() for err in result.errors)

    # Even with '?' and relative ', which', a declarative statement must be rejected
    result_rel = validator.validate_mcq(
        question="Paracrine signals move through the extracellular matrix, which elicits quick responses?",
        options=["Diffusion", "Osmosis", "Active transport", "Endocytosis"],
        correct_answer="Diffusion",
        context="Paracrine signals move by diffusion through the extracellular matrix.",
    )
    assert result_rel.is_valid is False
    assert any("declarative" in err.lower() for err in result_rel.errors)


def test_answer_question_factual_mismatch_rejected(validator):
    """Rejects questions whose subject/clause mismatches the supplied answer in context."""
    result = validator.validate_mcq(
        question="What do protons carry inside an atomic nucleus?",
        options=[
            "negative electric charge",
            "positive electric charge",
            "neutral mass",
            "magnetic spin",
        ],
        correct_answer="negative electric charge",
        context=(
            "Electrons carry a negative electric charge, whereas protons carry a positive "
            "electric charge inside an atomic nucleus."
        ),
    )
    assert result.is_valid is False
    assert result.check_breakdown.get("question_answer_consistent") is False
    assert any("mismatch" in err.lower() for err in result.errors)


def test_malformed_and_document_title_questions_rejected(validator):
    """Rejects colon-title pseudo-questions, incomplete stems, and unbalanced punctuation."""
    res_title = validator.validate_mcq(
        question="QuizGen AI: What?",
        options=[
            "College Educational Lecture Notes",
            "Machine Learning Tutorial",
            "Data Science Handbook",
            "Research Summary",
        ],
        correct_answer="College Educational Lecture Notes",
        context="QuizGen AI: College Educational Lecture Notes.",
    )
    assert res_title.is_valid is False
    assert res_title.check_breakdown.get("question_well_formed") is False

    res_incomplete = validator.validate_mcq(
        question="What is the?",
        options=["Chlorophyll", "Mitochondria", "Ribosome", "Nucleus"],
        correct_answer="Chlorophyll",
        context="Plants convert light energy into chemical energy through chlorophyll.",
    )
    assert res_incomplete.is_valid is False
    assert res_incomplete.check_breakdown.get("question_well_formed") is False


def test_repeated_wh_words_rejected(validator):
    """Rejects awkward repeated WH-word questions like 'What ... what percentage?'."""
    res_rep = validator.validate_mcq(
        question="What makes up about what percentage of earth's dry atmosphere?",
        options=["78 percent", "21 percent", "1 percent", "50 percent"],
        correct_answer="78 percent",
        context="Nitrogen makes up approximately 78 percent of Earth's dry atmosphere.",
    )
    assert res_rep.is_valid is False
    assert res_rep.check_breakdown.get("question_well_formed") is False
    assert any("repeated" in err.lower() for err in res_rep.errors)


def test_acronym_distractor_and_valid_multiclause_mcq(validator):
    """Rejects acronym equivalents as distractors while accepting consistent valid MCQs."""
    res_acronym = validator.validate_mcq(
        question="What branch of computer science builds intelligent machines?",
        options=["Artificial Intelligence", "AI", "Machine Learning", "Computer Vision"],
        correct_answer="Artificial Intelligence",
        context="Artificial intelligence is a branch of computer science.",
    )
    assert res_acronym.is_valid is False
    assert any("acronym" in err.lower() for err in res_acronym.errors)

    res_valid = validator.validate_mcq(
        question="Nitrogen makes up approximately what percentage of Earth's dry atmosphere?",
        options=["78 percent", "21 percent", "1 percent", "50 percent"],
        correct_answer="78 percent",
        context="Nitrogen makes up approximately 78 percent of Earth's dry atmosphere, while oxygen accounts for roughly 21 percent.",
    )
    assert res_valid.is_valid is True
    assert res_valid.check_breakdown.get("question_answer_consistent") is True
    assert res_valid.check_breakdown.get("question_well_formed") is True


def test_misspelled_technical_term_and_excessive_clause_rejected(validator):
    """Rejects technical spelling corruptions ('asthenasphere') and trailing unrelated clauses."""
    res_typo = validator.validate_mcq(
        question="What explain how the earth's lithosphere moves slowly over the underlying asthenasphere?",
        options=[
            "Continental drift and plate tectonics",
            "Volcanic eruptions",
            "Seafloor spreading",
            "Magnetic reversals",
        ],
        correct_answer="Continental drift and plate tectonics",
        context="Continental drift and plate tectonics explain how the Earth's lithosphere moves slowly over the underlying asthenosphere.",
    )
    assert res_typo.is_valid is False
    assert any("asthenasphere" in err.lower() and "asthenosphere" in err.lower() for err in res_typo.errors)

    res_typo_accent = validator.validate_mcq(
        question="What explain how the earth's lithosphere moves slowly over the underlying asthènessphere?",
        options=[
            "Continental drift and plate tectonics",
            "Volcanic eruptions",
            "Seafloor spreading",
            "Magnetic reversals",
        ],
        correct_answer="Continental drift and plate tectonics",
        context="Continental drift and plate tectonics explain how the Earth's lithosphere moves slowly over the underlying asthenosphere.",
    )
    assert res_typo_accent.is_valid is False
    assert any("asthenosphere" in err.lower() for err in res_typo_accent.errors)

    res_typo_trunc = validator.validate_mcq(
        question="What explain how the earth's lithosphere moves slowly over the underlying asthènes?",
        options=[
            "Continental drift and plate tectonics",
            "Volcanic eruptions",
            "Seafloor spreading",
            "Magnetic reversals",
        ],
        correct_answer="Continental drift and plate tectonics",
        context="Continental drift and plate tectonics explain how the Earth's lithosphere moves slowly over the underlying asthenosphere.",
    )
    assert res_typo_trunc.is_valid is False
    assert any("asthenosphere" in err.lower() for err in res_typo_trunc.errors)

    res_clause = validator.validate_mcq(
        question="Who introduced special relativity in 1905, and in 1929, Edwin Hubble demonstrated that the universe is expanding?",
        options=["Albert Einstein", "Isaac Newton", "James Watson", "Edwin Hubble"],
        correct_answer="Albert Einstein",
        context="In 1905, Albert Einstein introduced special relativity, and in 1929, Edwin Hubble demonstrated that the universe is expanding.",
    )
    assert res_clause.is_valid is False
    assert any("unrelated" in err.lower() or "clause" in err.lower() for err in res_clause.errors)

    # Valid technical spelling and concise multi-clause context must still pass
    res_clean = validator.validate_mcq(
        question="What explains how the Earth's lithosphere moves slowly over the underlying asthenosphere?",
        options=[
            "Plate tectonics",
            "Volcanic eruptions",
            "Erosion",
            "Sedimentation",
        ],
        correct_answer="Plate tectonics",
        context="Plate tectonics explains how the Earth's lithosphere moves slowly over the underlying asthenosphere.",
    )
    assert res_clean.is_valid is True


def test_heading_and_isolated_modifier_distractors_rejected(validator):
    """Rejects isolated modifiers ('Atomic') and section headings inside MCQ options."""
    res_adj = validator.validate_mcq(
        question="Electrons carry what type of charge?",
        options=["negative electric charge", "Protons", "Atomic", "Neutrons"],
        correct_answer="negative electric charge",
        context="Electrons carry a negative electric charge inside atoms.",
    )
    assert res_adj.is_valid is False
    assert any("atomic" in err.lower() and "modifier" in err.lower() for err in res_adj.errors)

    res_hdr = validator.validate_mcq(
        question="A catalyst accelerates a chemical reaction by lowering what?",
        options=["activation energy barrier", "Carbon", "Chapter 3: Cellular Processes", "Entropy"],
        correct_answer="activation energy barrier",
        context="A catalyst accelerates a chemical reaction by lowering the activation energy barrier.",
    )
    assert res_hdr.is_valid is False
    assert any("heading" in err.lower() for err in res_hdr.errors)


