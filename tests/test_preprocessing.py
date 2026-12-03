"""Unit tests for NLP preprocessing module."""

import pytest
from src.nlp.preprocessing import NLPPreprocessor, PreprocessedSentence, PreprocessedDocument


@pytest.fixture
def preprocessor() -> NLPPreprocessor:
    """Fixture providing an instance of NLPPreprocessor."""
    return NLPPreprocessor(use_spacy=True)


def test_clean_text_whitespace_and_normalization(preprocessor: NLPPreprocessor):
    """Tests whitespace collapsing and unicode character normalization."""
    raw = "  This   is  a   test    text.\n\n\n\nWith extra   linebreaks.  "
    cleaned = preprocessor.clean_text(raw)
    assert "This is a test text." in cleaned
    assert "With extra linebreaks." in cleaned
    assert "   " not in cleaned


def test_clean_text_preserves_technical_terms(preprocessor: NLPPreprocessor):
    """Tests that hyphenated terms and scientific notations are preserved."""
    technical = "Domain-independent AI systems process CO2 and 99.5% accuracy."
    cleaned = preprocessor.clean_text(technical)
    assert "Domain-independent" in cleaned or "domain-independent" in cleaned.lower()
    assert "CO2" in cleaned
    assert "99.5%" in cleaned


def test_sentence_tokenization(preprocessor: NLPPreprocessor):
    """Tests sentence boundary splitting."""
    text = "Artificial intelligence is transformative. It powers robotics. Can it reason?"
    sentences = preprocessor.tokenize_sentences(text)
    assert len(sentences) == 3
    assert sentences[0] == "Artificial intelligence is transformative."
    assert sentences[1] == "It powers robotics."
    assert sentences[2] == "Can it reason?"


def test_word_tokenization(preprocessor: NLPPreprocessor):
    """Tests word tokenization."""
    sent = "Neural networks learn representations."
    tokens = preprocessor.tokenize_words(sent)
    assert len(tokens) >= 4
    assert "Neural" in tokens
    assert "representations" in tokens


def test_stopword_removal_and_original_preservation(preprocessor: NLPPreprocessor):
    """Tests that stopwords are removed from token list while preserving original sentence."""
    sent = "This is a comprehensive study of deep learning."
    p_sent = preprocessor.preprocess_sentence(sent)

    # Original sentence must remain completely untouched for Phase 2
    assert p_sent.original == sent
    assert "comprehensive" in p_sent.tokens_without_stopwords
    assert "deep" in p_sent.tokens_without_stopwords
    assert "learning" in p_sent.tokens_without_stopwords
    assert "is" not in p_sent.tokens_without_stopwords
    assert "a" not in p_sent.tokens_without_stopwords


def test_lemmatization(preprocessor: NLPPreprocessor):
    """Tests lemmatization to base dictionary forms."""
    tokens = ["algorithms", "computes", "networks", "studying"]
    lemmas = preprocessor.lemmatize_tokens(tokens)
    assert "algorithm" in lemmas
    assert "network" in lemmas


def test_pos_tagging_and_categorization(preprocessor: NLPPreprocessor):
    """Tests POS tagging and categorization into grammatical groups."""
    tokens = ["Alan", "Turing", "developed", "intelligent", "machines", "rapidly"]
    pos_tags = preprocessor.tag_pos(tokens)
    categorized = preprocessor.categorize_pos(pos_tags)

    assert "nouns" in categorized
    assert "verbs" in categorized
    assert "adjectives" in categorized
    assert "adverbs" in categorized

    # Verify presence of words in respective categories
    all_nouns = categorized["nouns"] + categorized["proper_nouns"]
    assert any("machine" in n.lower() or "turing" in n.lower() for n in all_nouns)


def test_named_entity_recognition(preprocessor: NLPPreprocessor):
    """Tests extraction of named entities (persons, dates, organizations)."""
    text = "In 1950, Alan Turing published a landmark paper on computing machinery at Manchester."
    entities = preprocessor.extract_entities(text)

    entity_texts = [e["text"] for e in entities]
    assert any("Alan Turing" in name or "Turing" in name for name in entity_texts)
    assert any("1950" in e["text"] for e in entities)


def test_full_document_preprocessing(preprocessor: NLPPreprocessor):
    """Tests processing an entire multi-sentence document into PreprocessedDocument."""
    text = "Machine learning is powerful. It detects patterns in data. Scientists use it widely."
    doc = preprocessor.process_text(text)

    assert isinstance(doc, PreprocessedDocument)
    assert doc.total_sentences == 3
    assert len(doc.all_tokens) > 0
    assert len(doc.vocabulary) > 0
    assert len(doc.all_noun_chunks) > 0


def test_noun_chunk_extraction_in_preprocessor(preprocessor: NLPPreprocessor):
    """Tests direct noun chunk extraction preserving domain phrases."""
    sentence = "Convolutional neural networks analyze medical images effectively."
    chunks = preprocessor.extract_noun_chunks(sentence)
    chunks_lower = [c.lower() for c in chunks]
    assert any("neural networks" in c or "medical images" in c for c in chunks_lower)

