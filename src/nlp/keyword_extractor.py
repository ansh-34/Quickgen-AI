"""Keyword extraction module for QuizGen AI.

Implements two complementary keyword extraction strategies:
1. TF-IDF (Term Frequency-Inverse Document Frequency) using Scikit-learn:
   Extracts both unigrams and n-gram phrases, computes mathematical relevance
   scores, and ranks key terms across sentences or documents.
2. POS-Based Keyword Extraction:
   Linguistically extracts nouns, proper nouns, and noun phrases/chunks that
   represent core concepts and entities.

Provides side-by-side comparison between statistical (TF-IDF) and linguistic
(POS-based) extraction methods.
"""

from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple, Union
import re

from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import (
    DEFAULT_TOP_K_KEYWORDS,
    TFIDF_MAX_FEATURES,
    TFIDF_NGRAM_RANGE,
    get_logger,
)
from src.nlp.preprocessing import NLPPreprocessor

logger = get_logger("KeywordExtractor")


@dataclass
class ScoredKeyword:
    """Represents a single extracted keyword with its importance score."""
    keyword: str
    score: float
    method: str  # 'tfidf' or 'pos'


@dataclass
class KeywordComparisonResult:
    """Result comparing TF-IDF and POS-based keyword extraction."""
    top_k: int
    tfidf_keywords: List[ScoredKeyword]
    pos_keywords: List[ScoredKeyword]
    common_keywords: List[str]
    unique_to_tfidf: List[str]
    unique_to_pos: List[str]
    jaccard_similarity: float
    comparison_summary: str


class TFIDFKeywordExtractor:
    """Extracts keywords and phrases using Scikit-learn's TfidfVectorizer."""

    def __init__(
        self,
        ngram_range: Tuple[int, int] = TFIDF_NGRAM_RANGE,
        max_features: int = TFIDF_MAX_FEATURES,
        stop_words: str = "english",
    ) -> None:
        """Initializes the TF-IDF extractor.

        Args:
            ngram_range: Lower and upper boundary for n-grams (default: (1, 2)).
            max_features: Maximum number of features considered.
            stop_words: Stopwords language code or list.
        """
        self.ngram_range = ngram_range
        self.max_features = max_features
        self.stop_words = stop_words
        self.vectorizer = TfidfVectorizer(
            ngram_range=self.ngram_range,
            max_features=self.max_features,
            stop_words=self.stop_words,
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9_-]+\b",
            sublinear_tf=True,
        )

    def extract_from_corpus(
        self,
        documents: List[str],
        top_k: int = DEFAULT_TOP_K_KEYWORDS,
    ) -> List[List[ScoredKeyword]]:
        """Extracts top keywords for each document in a multi-document corpus.

        Args:
            documents: List of document text strings.
            top_k: Number of keywords to return per document.

        Returns:
            List of lists containing ScoredKeyword for each document.
        """
        if not documents:
            return []

        tfidf_matrix = self.vectorizer.fit_transform(documents)
        feature_names = self.vectorizer.get_feature_names_out()
        results: List[List[ScoredKeyword]] = []

        for row_idx in range(tfidf_matrix.shape[0]):
            row = tfidf_matrix.getrow(row_idx)
            scores = zip(row.indices, row.data)
            sorted_scores = sorted(scores, key=lambda x: x[1], reverse=True)

            doc_keywords = [
                ScoredKeyword(
                    keyword=feature_names[idx],
                    score=round(float(score), 4),
                    method="tfidf",
                )
                for idx, score in sorted_scores[:top_k]
            ]
            results.append(doc_keywords)

        return results

    def extract_from_text(
        self,
        text: str,
        sentences: Optional[List[str]] = None,
        top_k: int = DEFAULT_TOP_K_KEYWORDS,
    ) -> List[ScoredKeyword]:
        """Extracts top keywords from a single document text.

        If a list of sentences is not provided, the text is split into sentences
        to form an intra-document corpus, which enables TF-IDF to effectively
        evaluate term significance.

        Args:
            text: Document text.
            sentences: Optional pre-tokenized sentences.
            top_k: Number of keywords to return.

        Returns:
            List of ScoredKeyword objects ranked by score.
        """
        if not text or not text.strip():
            return []

        if sentences is None:
            preprocessor = NLPPreprocessor(use_spacy=False)
            sentences = preprocessor.tokenize_sentences(text)

        # If too few sentences, treat paragraphs or clauses as units
        if len(sentences) < 2:
            corpus = [text, text]  # Duplicate to allow TF-IDF computation
        else:
            corpus = sentences

        try:
            tfidf_matrix = self.vectorizer.fit_transform(corpus)
            feature_names = self.vectorizer.get_feature_names_out()

            # Aggregate scores across all sentences: compute summed TF-IDF for each term
            import numpy as np
            scores = np.asarray(tfidf_matrix.sum(axis=0)).flatten()

            ranked_indices = scores.argsort()[::-1]
            extracted: List[ScoredKeyword] = []
            seen_clean = set()

            for idx in ranked_indices:
                if len(extracted) >= top_k:
                    break
                word = feature_names[idx]
                score = float(scores[idx])
                if score <= 0.0:
                    continue

                clean_word = word.lower().strip()
                if clean_word not in seen_clean and len(clean_word) > 2:
                    seen_clean.add(clean_word)
                    extracted.append(
                        ScoredKeyword(
                            keyword=clean_word,
                            score=round(score, 4),
                            method="tfidf",
                        )
                    )

            return extracted
        except ValueError as e:
            logger.warning("TF-IDF extraction failed (e.g. empty vocab): %s", e)
            return []


class POSKeywordExtractor:
    """Extracts domain-relevant keywords using Part-of-Speech (POS) linguistic heuristics."""

    def __init__(self, preprocessor: Optional[NLPPreprocessor] = None) -> None:
        """Initializes POS extractor.

        Args:
            preprocessor: Preprocessor instance (creates one if omitted).
        """
        self.preprocessor = preprocessor or NLPPreprocessor(use_spacy=True)

    def extract_from_text(
        self,
        text: str,
        top_k: int = DEFAULT_TOP_K_KEYWORDS,
    ) -> List[ScoredKeyword]:
        """Extracts top keywords and noun phrases prioritizing nouns and proper nouns.

        Args:
            text: Document text string.
            top_k: Number of top keywords to return.

        Returns:
            List of ScoredKeyword objects ranked by frequency score.
        """
        if not text or not text.strip():
            return []

        cleaned = self.preprocessor.clean_text(text)
        candidates: List[str] = []

        # 1. If spaCy is available, extract noun chunks (phrases)
        if self.preprocessor._spacy is not None and "parser" in self.preprocessor._spacy.pipe_names:
            doc = self.preprocessor._spacy(cleaned)
            for chunk in doc.noun_chunks:
                # Clean chunk text: strip leading determiners/pronouns
                chunk_tokens = [
                    t.lemma_.lower() for t in chunk
                    if not t.is_stop and not t.is_punct and len(t.text) > 2
                ]
                if chunk_tokens:
                    candidates.append(" ".join(chunk_tokens))

            # Also add individual salient nouns & proper nouns
            for token in doc:
                if token.pos_ in ("NOUN", "PROPN") and not token.is_stop and len(token.text) > 2:
                    candidates.append(token.lemma_.lower())

        else:
            # 2. Fallback to NLTK POS pattern: (ADJ)* (NOUN)+
            sentences = self.preprocessor.tokenize_sentences(cleaned)
            for s in sentences:
                tokens = self.preprocessor.tokenize_words(s)
                pos_tags = self.preprocessor.tag_pos(tokens)

                current_phrase: List[str] = []
                for word, tag in pos_tags:
                    word_clean = word.lower()
                    if word_clean in self.preprocessor.stopwords or not re.search(r"\w", word):
                        if current_phrase:
                            candidates.append(" ".join(current_phrase))
                            current_phrase = []
                        continue

                    if tag.startswith("NN"):
                        current_phrase.append(self.preprocessor.lemmatize_tokens([word_clean])[0])
                    elif tag.startswith("JJ") and not current_phrase:
                        # Allow leading adjective
                        current_phrase.append(word_clean)
                    else:
                        if current_phrase:
                            candidates.append(" ".join(current_phrase))
                            current_phrase = []

                if current_phrase:
                    candidates.append(" ".join(current_phrase))

        # Filter candidates
        valid_candidates = [
            c.strip() for c in candidates
            if len(c.strip()) > 2 and c.strip().lower() not in self.preprocessor.stopwords
        ]

        if not valid_candidates:
            return []

        # Frequency counting and normalized scoring
        counts = Counter(valid_candidates)
        max_count = max(counts.values()) if counts else 1

        top_candidates = counts.most_common(top_k * 2)
        extracted: List[ScoredKeyword] = []
        seen = set()

        for term, freq in top_candidates:
            if len(extracted) >= top_k:
                break
            if term not in seen:
                seen.add(term)
                norm_score = round(freq / max_count, 4)
                extracted.append(
                    ScoredKeyword(
                        keyword=term,
                        score=norm_score,
                        method="pos",
                    )
                )

        return extracted


class KeywordExtractor:
    """Unified keyword extraction interface supporting TF-IDF, POS, and comparison."""

    def __init__(self, top_k: int = DEFAULT_TOP_K_KEYWORDS) -> None:
        """Initializes the unified keyword extractor.

        Args:
            top_k: Default number of keywords to extract.
        """
        self.top_k = top_k
        self.tfidf_extractor = TFIDFKeywordExtractor()
        self.pos_extractor = POSKeywordExtractor()

    def extract_keywords(
        self,
        text: str,
        method: str = "tfidf",
        top_k: Optional[int] = None,
        sentences: Optional[List[str]] = None,
    ) -> List[ScoredKeyword]:
        """Extracts keywords using the chosen method ('tfidf' or 'pos').

        Args:
            text: Input text.
            method: 'tfidf' or 'pos'.
            top_k: Number of keywords to return (defaults to self.top_k).
            sentences: Optional sentence list for TF-IDF.

        Returns:
            List of ScoredKeyword objects.
        """
        k = top_k if top_k is not None else self.top_k
        if method.lower() == "pos":
            return self.pos_extractor.extract_from_text(text, top_k=k)
        return self.tfidf_extractor.extract_from_text(text, sentences=sentences, top_k=k)

    def compare_methods(
        self,
        text: str,
        top_k: Optional[int] = None,
        sentences: Optional[List[str]] = None,
    ) -> KeywordComparisonResult:
        """Performs side-by-side comparison between TF-IDF and POS keyword extraction.

        Args:
            text: Input text.
            top_k: Number of top keywords to inspect.
            sentences: Optional pre-extracted sentences.

        Returns:
            KeywordComparisonResult detailing mutual, unique, and overlap metrics.
        """
        k = top_k if top_k is not None else self.top_k

        tfidf_res = self.tfidf_extractor.extract_from_text(text, sentences=sentences, top_k=k)
        pos_res = self.pos_extractor.extract_from_text(text, top_k=k)

        tfidf_words = {kw.keyword.lower() for kw in tfidf_res}
        pos_words = {kw.keyword.lower() for kw in pos_res}

        common = sorted(list(tfidf_words.intersection(pos_words)))
        unique_tfidf = sorted(list(tfidf_words - pos_words))
        unique_pos = sorted(list(pos_words - tfidf_words))

        union_len = len(tfidf_words.union(pos_words))
        jaccard = round(len(common) / union_len, 4) if union_len > 0 else 0.0

        summary = (
            f"Keyword Comparison (Top {k}):\n"
            f"- TF-IDF Keywords: {', '.join([f'{k.keyword} ({k.score})' for k in tfidf_res])}\n"
            f"- POS Keywords:    {', '.join([f'{k.keyword} ({k.score})' for k in pos_res])}\n"
            f"- Overlap ({len(common)}): {', '.join(common) if common else 'None'}\n"
            f"- Unique to TF-IDF: {', '.join(unique_tfidf) if unique_tfidf else 'None'}\n"
            f"- Unique to POS:    {', '.join(unique_pos) if unique_pos else 'None'}\n"
            f"- Jaccard Similarity: {jaccard}"
        )

        return KeywordComparisonResult(
            top_k=k,
            tfidf_keywords=tfidf_res,
            pos_keywords=pos_res,
            common_keywords=common,
            unique_to_tfidf=unique_tfidf,
            unique_to_pos=unique_pos,
            jaccard_similarity=jaccard,
            comparison_summary=summary,
        )
