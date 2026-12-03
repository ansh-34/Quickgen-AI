"""Unit tests for keyword extraction, sentence extraction, and the unified pipeline."""

from pathlib import Path
import json
import pytest

from src.nlp.keyword_extractor import (
    KeywordExtractor,
    POSKeywordExtractor,
    TFIDFKeywordExtractor,
)
from src.nlp.sentence_extractor import SentenceExtractor
from src.pipeline import QuizGenNLPPipeline, run_pipeline


SAMPLE_EDUCATIONAL_TEXT = (
    "Machine learning is an application of artificial intelligence that provides systems "
    "the ability to automatically learn and improve from experience without being explicitly programmed. "
    "Machine learning focuses on the development of computer programs that can access data and use it learn for themselves. "
    "The primary aim is to allow the computers to learn automatically without human intervention or assistance. "
    "Supervised learning algorithms can apply what has been learned in the past to new data using labeled examples. "
    "In contrast, unsupervised learning algorithms are used when the information used to train is neither classified nor labeled."
)


def test_tfidf_keyword_extraction():
    """Tests TF-IDF keyword extraction and ranking."""
    extractor = TFIDFKeywordExtractor(ngram_range=(1, 2))
    keywords = extractor.extract_from_text(SAMPLE_EDUCATIONAL_TEXT, top_k=5)

    assert len(keywords) == 5
    # Verify scores are ranked descending
    scores = [k.score for k in keywords]
    assert scores == sorted(scores, reverse=True)
    # Check that high-salience terms are detected
    kw_names = [k.keyword for k in keywords]
    assert any("learning" in k or "machine" in k or "algorithm" in k for k in kw_names)


def test_pos_keyword_extraction():
    """Tests linguistic POS-based keyword extraction."""
    extractor = POSKeywordExtractor()
    keywords = extractor.extract_from_text(SAMPLE_EDUCATIONAL_TEXT, top_k=5)

    assert len(keywords) > 0
    kw_names = [k.keyword for k in keywords]
    # Nouns should dominate
    assert any("learning" in k or "machine" in k or "intelligence" in k or "data" in k for k in kw_names)


def test_keyword_comparison_method():
    """Tests side-by-side comparison between TF-IDF and POS extraction."""
    extractor = KeywordExtractor(top_k=8)
    comparison = extractor.compare_methods(SAMPLE_EDUCATIONAL_TEXT, top_k=8)

    assert comparison.top_k == 8
    assert len(comparison.tfidf_keywords) > 0
    assert len(comparison.pos_keywords) > 0
    assert isinstance(comparison.jaccard_similarity, float)
    assert 0.0 <= comparison.jaccard_similarity <= 1.0
    assert len(comparison.comparison_summary) > 0


def test_sentence_extraction_ranking_and_filtering():
    """Tests important sentence scoring, ranking, and length filtering."""
    extractor = SentenceExtractor(default_top_n=3, min_words=5, max_words=60)
    results = extractor.extract_important_sentences(SAMPLE_EDUCATIONAL_TEXT, top_n=3)

    assert len(results) == 3
    # Scores must be sorted descending
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)

    for r in results:
        # Check original sentence preservation
        assert len(r.sentence.strip()) > 0
        assert r.score > 0.0
        assert isinstance(r.keywords, list)
        # Verify sentence is present in original text
        assert r.sentence in SAMPLE_EDUCATIONAL_TEXT


def test_unified_pipeline_execution(tmp_path: Path):
    """Tests end-to-end pipeline execution on a document file."""
    doc_path = tmp_path / "AI_Notes.txt"
    doc_path.write_text(SAMPLE_EDUCATIONAL_TEXT, encoding="utf-8")
    out_json = tmp_path / "AI_Notes_output.json"

    pipeline = QuizGenNLPPipeline(top_k_keywords=5, top_n_sentences=3)
    result = pipeline.process_file(
        file_path=doc_path,
        save_extracted_text=True,
        save_output_json=True,
        output_json_path=out_json,
    )

    # Validate output schema matching Phase 1 & Phase 2/3 requirements
    assert result["document_name"] == "AI_Notes.txt"
    assert "extracted_text" in result
    assert "Machine learning is an application" in result["extracted_text"]
    assert result["total_sentences"] >= 4
    assert isinstance(result["original_sentences"], list)
    assert len(result["original_sentences"]) == result["total_sentences"]
    assert isinstance(result["noun_chunks"], list)
    assert len(result["noun_chunks"]) > 0
    assert isinstance(result["keywords"], list)
    assert len(result["keywords"]) <= 5
    assert isinstance(result["entities"], list)
    assert isinstance(result["important_sentences"], list)
    assert len(result["important_sentences"]) == 3

    # Check structure of each important sentence item
    first_sent = result["important_sentences"][0]
    assert "sentence" in first_sent
    assert "score" in first_sent
    assert "keywords" in first_sent
    assert 0.0 <= first_sent["score"] <= 1.0

    # Verify JSON file written to disk
    assert out_json.exists()
    with open(out_json, "r", encoding="utf-8") as f:
        loaded = json.load(f)
    assert loaded["document_name"] == "AI_Notes.txt"


def test_sentence_extractor_filters_titles_headings_pages_and_fragments():
    """Verifies SentenceExtractor removes titles, headings, page numbers, fragments, and boilerplate."""
    noisy_doc = (
        "QuizGen AI: College Educational Lecture Notes. "
        "Chapter 1: Foundations of Computing Systems. "
        "Page 1 of 12. "
        "Neural networks. "
        "In this lecture, we will review key concepts. "
        "Photosynthesis is the biological process by which green plants convert sunlight into chemical energy. "
        "Deep learning utilizes multi-layered artificial neural networks to extract representations from raw data."
    )
    extractor = SentenceExtractor(default_top_n=5, min_words=5, max_words=60)
    extracted = extractor.extract_important_sentences(noisy_doc, top_n=5)
    texts = [item.sentence for item in extracted]

    assert len(texts) == 2
    assert any("Photosynthesis is the biological process" in t for t in texts)
    assert any("Deep learning utilizes multi-layered" in t for t in texts)
    assert not any("QuizGen AI: College Educational" in t for t in texts)
    assert not any("Chapter 1:" in t for t in texts)
    assert not any("Page 1 of 12" in t for t in texts)
    assert not any("In this lecture" in t for t in texts)


