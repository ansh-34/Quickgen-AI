"""Unit tests for Distractor Generator module."""

import pytest
from unittest.mock import MagicMock

from src.mcq_generation.distractor_generator import DistractorGenerator, DistractorResult


@pytest.fixture(scope="module")
def generator():
    """Provides a shared DistractorGenerator instance."""
    return DistractorGenerator()


def test_wordnet_cohyponyms(generator):
    """Verifies retrieval of sister terms under common hypernym."""
    cohyponyms = generator.get_wordnet_cohyponyms("oxygen")
    assert len(cohyponyms) > 0
    cohypo_lower = [c.lower() for c in cohyponyms]
    assert "oxygen" not in cohypo_lower
    # All returned candidates should be valid non-empty concept strings
    assert all(isinstance(c, str) and len(c.strip()) > 0 for c in cohyponyms)


def test_wordnet_synonym_detection(generator):
    """Verifies that synonyms of the correct answer are identified."""
    syns = generator.get_wordnet_synonyms("planet")
    assert "major planet" in syns or len(syns) > 0


def test_spacy_document_candidates(generator):
    """Verifies candidate extraction from broader document text."""
    doc_text = (
        "In supervised learning, algorithms include linear regression, decision trees, "
        "and support vector machines. Deep learning utilizes artificial neural networks."
    )
    cands = generator.get_spacy_document_candidates(doc_text, target_answer="linear regression")
    assert len(cands) > 0
    cands_lower = [c.lower() for c in cands]
    assert "linear regression" not in cands_lower
    assert any("tree" in c or "machine" in c or "network" in c for c in cands_lower)


def test_generate_distractors_success(generator):
    """Verifies generation of 3 valid distractors for a scientific concept."""
    res = generator.generate_distractors(
        correct_answer="Oxygen",
        context="Earth's atmosphere is composed of 78 percent nitrogen and 21 percent oxygen.",
        question="What is the second most abundant gas in Earth's atmosphere?",
        document_text="Atmospheric gases include nitrogen, carbon dioxide, argon, hydrogen, and helium.",
    )

    assert isinstance(res, DistractorResult)
    assert res.status == "success"
    assert len(res.distractors) == 3
    # Distractors must not include the correct answer
    assert "oxygen" not in [d.lower() for d in res.distractors]
    # Distractors must be unique
    assert len(set(res.distractors)) == 3


def test_insufficient_distractors_returns_failure(generator):
    """Verifies that when plausible distractors cannot be found, failure is returned rather than hallucination."""
    # Using an obscure nonsense string with no co-hyponyms or context candidates
    res = generator.generate_distractors(
        correct_answer="Xylophonoform12345",
        context="Xylophonoform12345 is unique.",
        question="What is unique?",
        document_text="Xylophonoform12345 is unique.",
    )

    assert res.status == "insufficient_distractors"
    assert len(res.distractors) < 3
    assert "did not fabricate" in res.message.lower()


def test_mocked_semantic_similarity_ranking():
    """Tests semantic ranking logic using mock embedding similarities."""
    gen = DistractorGenerator.__new__(DistractorGenerator)
    gen.min_similarity = 0.20
    gen.max_similarity = 0.88
    gen.compute_similarity = MagicMock(return_value=[0.55, 0.52, 0.58, 0.95, 0.10])
    gen.get_wordnet_synonyms = MagicMock(return_value=set())

    candidates = [
        ("Candidate A", "doc"),
        ("Candidate B", "doc"),
        ("Candidate C", "doc"),
        ("Candidate D (too similar)", "doc"),
        ("Candidate E (too far)", "doc"),
    ]

    selected, evaluated = gen.filter_and_rank_candidates(
        raw_candidates=candidates,
        correct_answer="Target Answer",
        context="Target Answer context passage.",
        question="What is Target Answer?",
        top_k=3,
    )

    assert len(selected) == 3
    assert "Candidate D (too similar)" not in selected
    assert "Candidate E (too far)" not in selected


def test_question_stem_distractor_filtering():
    """Verifies candidates appearing in the normalized question stem are rejected."""
    gen = DistractorGenerator.__new__(DistractorGenerator)
    gen.min_similarity = 0.20
    gen.max_similarity = 0.88
    gen.compute_similarity = MagicMock(return_value=[0.55, 0.52, 0.56, 0.54, 0.51])
    gen.get_wordnet_synonyms = MagicMock(return_value=set())

    candidates = [
        ("Neural Networks", "doc"),
        ("Visual Imagery", "doc"),
        ("Support Vector Machines", "doc"),
        ("Decision Trees", "doc"),
        ("Random Forests", "doc"),
    ]
    selected, evaluated = gen.filter_and_rank_candidates(
        raw_candidates=candidates,
        correct_answer="Deep Learning",
        context="Deep learning outperforms classical algorithms on visual imagery.",
        question="Which neural networks analyze visual imagery effectively?",
        top_k=3,
    )
    assert "Neural Networks" not in selected
    assert "Visual Imagery" not in selected
    assert set(selected) == {"Support Vector Machines", "Decision Trees", "Random Forests"}
    rejected_reasons = {e.text: e.rejection_reason for e in evaluated if not e.is_valid}
    assert "question stem" in rejected_reasons["Neural Networks"].lower()


def test_synonym_and_missing_wordnet_graceful_handling(generator, monkeypatch):
    """Verifies WordNet synonyms are excluded and missing WordNet fails gracefully."""
    # 1. Synonym rejection check
    assert generator.are_wordnet_synonyms("car", "automobile") is True

    # 2. Missing WordNet graceful fallback
    from nltk.corpus import wordnet as wn
    monkeypatch.setattr(wn, "synsets", lambda *args, **kwargs: (_ for _ in ()).throw(LookupError("missing wordnet")))
    assert generator.get_wordnet_cohyponyms("oxygen") == []
    assert generator.get_wordnet_hypernyms_and_hyponyms("oxygen") == []
    assert generator.get_wordnet_synonyms("oxygen") == set()


def test_numeric_and_year_distractor_category_matching(generator):
    """Verifies numeric/year answers select numbers/years and reject mismatched categories."""
    # 1. Numeric document with other numbers -> selects numbers only
    res_num = generator.generate_distractors(
        correct_answer="6",
        context="Carbon has an atomic number of 6.",
        question="What is the atomic number of carbon?",
        document_text="Carbon has atomic number 6, oxygen has 8, neon has 10, magnesium has 12, and silicon has 14.",
    )
    assert res_num.status == "success"
    assert len(res_num.distractors) == 3
    assert all(d.strip().isdigit() for d in res_num.distractors)

    # 2. Year document with multiple years -> selects years only
    res_yr = generator.generate_distractors(
        correct_answer="1950",
        context="In 1950, Alan Turing published his seminal computing paper.",
        question="In what year did Alan Turing publish his seminal computing paper?",
        document_text="Key AI milestones occurred in 1936, 1943, 1950, 1956, and 1969.",
    )
    assert res_yr.status == "success"
    assert set(res_yr.distractors).issubset({"1936", "1943", "1956", "1969"})

    # 3. Single-year document with only non-year concepts -> rejects rather than mixing categories
    res_reject = generator.generate_distractors(
        correct_answer="1950",
        context="In 1950, Alan Turing published a paper on artificial intelligence.",
        question="In what year did Alan Turing publish a paper on artificial intelligence?",
        document_text="Artificial intelligence includes machine learning, deep learning, and computer vision.",
    )
    assert res_reject.status == "insufficient_distractors"
    assert len(res_reject.distractors) == 0


def test_distractor_rejects_colisted_acronyms_broad_and_lemma_duplicates():
    """Ensures co-listed items, acronyms, generic fillers, and lemma duplicates are excluded."""
    gen = DistractorGenerator.__new__(DistractorGenerator)
    gen.min_similarity = 0.20
    gen.max_similarity = 0.88
    gen.compute_similarity = MagicMock(return_value=[0.55] * 7)
    gen.get_wordnet_synonyms = MagicMock(return_value=set())

    candidates = [
        ("Francis Crick", "context_entity"),       # Co-listed right with James Watson
        ("Science", "keyword"),                    # Overly broad filler
        ("Computer Systems", "document_concept"),
        ("Computers", "document_concept"),         # Lemma overlap with Computer Systems
        ("Robotics", "document_concept"),
        ("Deep Learning", "document_concept"),
        ("ML", "document_concept"),                # Acronym for Machine Learning
    ]
    selected, evaluated = gen.filter_and_rank_candidates(
        raw_candidates=candidates,
        correct_answer="Machine Learning",
        context="In 1953, James Watson and Francis Crick worked in biology, while Machine Learning analyzes patterns.",
        question="What field analyzes patterns automatically?",
        top_k=3,
    )
    assert "ML" not in selected
    assert "Science" not in selected
    assert not ("Computer Systems" in selected and "Computers" in selected)

    selected_watson, _ = gen.filter_and_rank_candidates(
        raw_candidates=[
            ("Francis Crick", "context_entity"),
            ("Isaac Newton", "document_concept"),
            ("Alan Turing", "document_concept"),
            ("Albert Einstein", "document_concept"),
        ],
        correct_answer="James Watson",
        context="In 1953, James Watson and Francis Crick published the double-helix model.",
        question="Who published the double-helix model in 1953?",
        top_k=3,
    )
    assert "Francis Crick" not in selected_watson
    assert len(selected_watson) == 3


def test_distractor_rejects_headings_and_isolated_modifiers(generator):
    """Verifies document headings and isolated adjectives like 'Atomic' or 'Cellular' are filtered out."""
    gen = DistractorGenerator.__new__(DistractorGenerator)
    gen.min_similarity = 0.20
    gen.max_similarity = 0.88
    gen.nlp = generator.nlp
    gen.compute_similarity = MagicMock(return_value=[0.55] * 6)
    gen.get_wordnet_synonyms = MagicMock(return_value=set())

    candidates = [
        ("Atomic", "keyword"),
        ("Cellular", "keyword"),
        ("Chapter 3: Biology Overview", "document_concept"),
        ("Positive Charge", "document_concept"),
        ("Neutral Charge", "document_concept"),
        ("Magnetic Flux", "document_concept"),
    ]
    selected, evaluated = gen.filter_and_rank_candidates(
        raw_candidates=candidates,
        correct_answer="negative electric charge",
        context="Electrons carry a negative electric charge inside an atomic nucleus.",
        question="Electrons carry what type of charge?",
        top_k=3,
    )
    assert "Atomic" not in selected
    assert "Cellular" not in selected
    assert "Chapter 3: Biology Overview" not in selected
    assert len(selected) == 3


