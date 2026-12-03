"""Important sentence extraction module for QuizGen AI.

Extracts high-salience sentences suitable for MCQ question generation (Phase 2)
using hybrid statistical and linguistic scoring:
- TF-IDF sentence scoring
- Keyword frequency & coverage
- Sentence length filtering (filtering uninformative/fragmented text)
- Named entity bonus
- Strict deduplication of near-identical sentences
- Preservation of original verbatim sentence syntax
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import (
    DEFAULT_TOP_N_SENTENCES,
    MAX_SENTENCE_WORDS,
    MIN_SENTENCE_WORDS,
    get_logger,
)
from src.nlp.keyword_extractor import KeywordExtractor, ScoredKeyword
from src.nlp.preprocessing import NLPPreprocessor, PreprocessedSentence
from src.nlp.question_quality import (
    BOILERPLATE_LINE_PATTERNS,
    PAGE_NUMBER_PATTERN,
    has_finite_verb,
    is_heading_or_non_educational_line,
)

logger = get_logger("SentenceExtractor")


@dataclass
class ImportantSentence:
    """Represents a scored, candidate sentence for question generation.

    Attributes:
        sentence: Verbatim original sentence text (essential for Phase 2).
        score: Normalized importance score between 0.0 and 1.0.
        keywords: Sublist of document keywords found inside this sentence.
        sentence_index: Original index position within the document.
        word_count: Total word count in the sentence.
    """
    sentence: str
    score: float
    keywords: List[str] = field(default_factory=list)
    sentence_index: int = 0
    word_count: int = 0

    def to_dict(self) -> Dict[str, object]:
        """Converts to JSON-serializable dictionary format expected by Phase 2."""
        return {
            "sentence": self.sentence,
            "score": round(self.score, 4),
            "keywords": self.keywords,
        }


class SentenceExtractor:
    """Extracts the most salient sentences from text using hybrid statistical heuristics."""

    def __init__(
        self,
        min_words: int = MIN_SENTENCE_WORDS,
        max_words: int = MAX_SENTENCE_WORDS,
        default_top_n: int = DEFAULT_TOP_N_SENTENCES,
    ) -> None:
        """Initializes the sentence extractor.

        Args:
            min_words: Minimum word length threshold for candidate sentences.
            max_words: Maximum word length threshold.
            default_top_n: Default number of sentences to extract.
        """
        self.min_words = min_words
        self.max_words = max_words
        self.default_top_n = default_n = default_top_n
        self.preprocessor = NLPPreprocessor(use_spacy=True)
        self.keyword_extractor = KeywordExtractor()

    def _is_valid_sentence(
        self,
        sentence: str,
        preprocessed: Optional[PreprocessedSentence] = None,
    ) -> bool:
        """Filters out document titles, section headings, page numbers, short fragments, and boilerplate."""
        s_clean = (sentence or "").strip()
        if not s_clean or is_heading_or_non_educational_line(s_clean):
            return False

        words = re.findall(r"\b[A-Za-z0-9_-]+\b", s_clean)
        if len(words) < self.min_words or len(words) > self.max_words:
            return False

        # Filter digit/symbol-heavy fragments (e.g. tables, formulas without prose)
        alpha_words = [w for w in words if re.search(r"[A-Za-z]", w)]
        non_space = re.sub(r"\s+", "", s_clean)
        if non_space and (sum(c.isdigit() for c in non_space) / len(non_space)) > 0.45 and len(alpha_words) < 5:
            return False

        return True

    def _calculate_similarity(self, s1: str, s2: str) -> float:
        """Calculates token Jaccard similarity between two sentences for deduplication."""
        set1 = set(re.findall(r"\b\w+\b", s1.lower()))
        set2 = set(re.findall(r"\b\w+\b", s2.lower()))
        if not set1 or not set2:
            return 0.0
        return len(set1.intersection(set2)) / len(set1.union(set2))

    def extract_important_sentences(
        self,
        text: str,
        sentences: Optional[List[PreprocessedSentence]] = None,
        keywords: Optional[List[ScoredKeyword]] = None,
        top_n: Optional[int] = None,
    ) -> List[ImportantSentence]:
        """Extracts and ranks the most informative sentences from text.

        Args:
            text: Raw or cleaned document text.
            sentences: Optional pre-processed sentences from NLPPreprocessor.
            keywords: Optional list of ScoredKeywords from KeywordExtractor.
            top_n: Number of sentences to return.

        Returns:
            List of ImportantSentence objects ranked in descending order of score.
        """
        n = top_n if top_n is not None else self.default_top_n

        # If sentences not supplied, preprocess the text
        if sentences is None:
            doc_prep = self.preprocessor.process_text(text)
            sentences = doc_prep.sentences

        if not sentences:
            logger.warning("No sentences found in input text.")
            return []

        # If keywords not supplied, extract top TF-IDF keywords
        if keywords is None:
            keywords = self.keyword_extractor.extract_keywords(text, method="tfidf", top_k=15)

        keyword_list = [k.keyword.lower() for k in keywords]
        keyword_weight_map = {k.keyword.lower(): k.score for k in keywords}

        # Filter candidate sentences by validity
        candidate_indices: List[int] = []
        candidate_texts: List[str] = []

        for idx, s in enumerate(sentences):
            if self._is_valid_sentence(s.original, preprocessed=s):
                candidate_indices.append(idx)
                candidate_texts.append(s.cleaned)

        if not candidate_texts:
            logger.warning("No sentences passed length and validity filtering.")
            # Conservative fallback: only verbal non-boilerplate sentences >= 3 words
            for idx, s in enumerate(sentences):
                s_orig = s.original.strip()
                if (
                    len(s_orig.split()) >= 3
                    and not PAGE_NUMBER_PATTERN.match(s_orig)
                    and not BOILERPLATE_LINE_PATTERNS.search(s_orig)
                    and has_finite_verb(s_orig)
                ):
                    candidate_indices.append(idx)
                    candidate_texts.append(s.cleaned)

        if not candidate_texts:
            return []

        # 1. TF-IDF Sentence Scoring
        tfidf_scores = np.zeros(len(candidate_texts))
        try:
            vectorizer = TfidfVectorizer(
                ngram_range=(1, 2),
                stop_words="english",
                token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9_-]+\b",
            )
            tfidf_matrix = vectorizer.fit_transform(candidate_texts)
            # Sum TF-IDF weights per sentence and normalize by length
            for i in range(tfidf_matrix.shape[0]):
                row = tfidf_matrix.getrow(i)
                data_sum = float(row.data.sum()) if row.data.size > 0 else 0.0
                word_len = max(len(candidate_texts[i].split()), 1)
                tfidf_scores[i] = data_sum / np.log(word_len + 1.0)
        except ValueError:
            # If TF-IDF matrix empty, use uniform scores
            tfidf_scores = np.ones(len(candidate_texts))

        max_tfidf = tfidf_scores.max() if tfidf_scores.size > 0 and tfidf_scores.max() > 0 else 1.0
        norm_tfidf = tfidf_scores / max_tfidf

        # 2. Keyword Coverage & Entity Bonus Scoring
        scored_candidates: List[ImportantSentence] = []

        for local_idx, orig_idx in enumerate(candidate_indices):
            s_obj = sentences[orig_idx]
            sent_text_lower = s_obj.original.lower()

            # Find matching keywords in this sentence
            matched_keywords: List[str] = []
            kw_score_sum = 0.0
            for kw in keyword_list:
                # Word boundary match for single words, substring for multi-word phrases
                pattern = r"\b" + re.escape(kw) + r"\b" if " " not in kw else re.escape(kw)
                if re.search(pattern, sent_text_lower):
                    matched_keywords.append(kw)
                    kw_score_sum += keyword_weight_map.get(kw, 1.0)

            # Keyword density
            kw_density = (len(matched_keywords) / max(len(keyword_list), 1))

            # Named entity bonus (sentences with named entities make great question stems)
            entity_count = len(s_obj.entities)
            entity_bonus = min(entity_count * 0.1, 0.3)

            # Length optimal bonus (ideal educational sentences: 12-30 words)
            words_count = len(s_obj.original.split())
            if 10 <= words_count <= 35:
                length_mult = 1.0
            elif words_count < 10:
                length_mult = 0.7
            else:
                length_mult = 0.85

            # Composite weighted score:
            # 40% TF-IDF + 40% Keyword Coverage + 20% Entity Bonus, scaled by length quality
            raw_composite = (0.40 * norm_tfidf[local_idx]) + (0.40 * kw_density) + (0.20 * entity_bonus)
            final_score = float(np.clip(raw_composite * length_mult, 0.05, 1.0))

            scored_candidates.append(
                ImportantSentence(
                    sentence=s_obj.original,
                    score=final_score,
                    keywords=matched_keywords,
                    sentence_index=orig_idx,
                    word_count=words_count,
                )
            )

        # 3. Sort by score in descending order
        scored_candidates.sort(key=lambda x: x.score, reverse=True)

        # 4. Strict Deduplication (avoid near-identical sentences)
        deduplicated: List[ImportantSentence] = []
        for candidate in scored_candidates:
            if len(deduplicated) >= n:
                break

            is_duplicate = False
            for accepted in deduplicated:
                if self._calculate_similarity(candidate.sentence, accepted.sentence) > 0.75:
                    is_duplicate = True
                    break

            if not is_duplicate:
                deduplicated.append(candidate)

        return deduplicated

