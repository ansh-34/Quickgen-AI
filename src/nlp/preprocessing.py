"""NLP Preprocessing module for QuizGen AI.

Combines NLTK and spaCy to perform comprehensive linguistic preprocessing:
- Text normalization & cleaning (preserving technical terms and punctuation)
- Sentence tokenization
- Word tokenization
- Stopword filtering (with original sentence preservation)
- Lemmatization
- POS tagging & categorization (nouns, proper nouns, verbs, adjectives, adverbs)
- Named Entity Recognition (NER)
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple, Union
import re
import unicodedata

from src.config import SPACY_MODEL, get_logger

logger = get_logger("NLPPreprocessing")

# Lazy-loaded globals for NLP libraries
_spacy_nlp = None
_nltk_initialized = False
_nltk_stopwords: Optional[Set[str]] = None
_nltk_lemmatizer = None


def _ensure_nltk_resources() -> None:
    """Safely initializes required NLTK resources without triggering unneeded downloads."""
    global _nltk_initialized, _nltk_stopwords, _nltk_lemmatizer
    if _nltk_initialized:
        return

    import nltk

    # Check each resource safely; only download if genuinely missing
    def _has_resource(res_paths: List[str]) -> bool:
        for p in res_paths:
            try:
                if nltk.data.find(p):
                    return True
            except (LookupError, OSError):
                continue
        return False

    resource_map = [
        (["tokenizers/punkt", "tokenizers/punkt.zip", "tokenizers/punkt_tab", "tokenizers/punkt_tab.zip"], "punkt"),
        (["corpora/stopwords", "corpora/stopwords.zip"], "stopwords"),
        (["taggers/averaged_perceptron_tagger", "taggers/averaged_perceptron_tagger.zip", "taggers/averaged_perceptron_tagger_eng", "taggers/averaged_perceptron_tagger_eng.zip"], "averaged_perceptron_tagger"),
        (["corpora/wordnet", "corpora/wordnet.zip"], "wordnet"),
        (["corpora/omw-1.4", "corpora/omw-1.4.zip"], "omw-1.4"),
    ]

    for paths, pkg_name in resource_map:
        if not _has_resource(paths):
            try:
                nltk.download(pkg_name, quiet=True)
            except Exception as e:
                logger.debug("Optional NLTK resource %s skipped: %s", pkg_name, e)

    from nltk.corpus import stopwords
    from nltk.stem import WordNetLemmatizer

    try:
        _nltk_stopwords = set(stopwords.words("english"))
    except Exception:
        # Fallback minimal stopword set if download fails
        _nltk_stopwords = {
            "a", "about", "above", "after", "again", "against", "all", "am", "an", "and",
            "any", "are", "aren't", "as", "at", "be", "because", "been", "before", "being",
            "below", "between", "both", "but", "by", "can't", "cannot", "could", "couldn't",
            "did", "didn't", "do", "does", "doesn't", "doing", "don't", "down", "during",
            "each", "few", "for", "from", "further", "had", "hadn't", "has", "hasn't",
            "have", "haven't", "having", "he", "he'd", "he'll", "he's", "her", "here",
            "here's", "hers", "herself", "him", "himself", "his", "how", "how's", "i",
            "i'd", "i'll", "i'm", "i've", "if", "in", "into", "is", "isn't", "it", "it's",
            "its", "itself", "let's", "me", "more", "most", "mustn't", "my", "myself",
            "no", "nor", "not", "of", "off", "on", "once", "only", "or", "other", "ought",
            "our", "ours", "ourselves", "out", "over", "own", "same", "shan't", "she",
            "she'd", "she'll", "she's", "should", "shouldn't", "so", "some", "such",
            "than", "that", "that's", "the", "their", "theirs", "them", "themselves",
            "then", "there", "there's", "these", "they", "they'd", "they'll", "they're",
            "they've", "this", "those", "through", "to", "too", "under", "until", "up",
            "very", "was", "wasn't", "we", "we'd", "we'll", "we're", "we've", "were",
            "weren't", "what", "what's", "when", "when's", "where", "where's", "which",
            "while", "who", "who's", "whom", "why", "why's", "with", "won't", "would",
            "wouldn't", "you", "you'd", "you'll", "you're", "you've", "your", "yours",
            "yourself", "yourselves"
        }

    _nltk_lemmatizer = WordNetLemmatizer()
    _nltk_initialized = True


def get_spacy_pipeline():
    """Retrieves or loads the spaCy language pipeline."""
    global _spacy_nlp
    if _spacy_nlp is not None:
        return _spacy_nlp

    import spacy

    try:
        _spacy_nlp = spacy.load(SPACY_MODEL)
    except OSError:
        logger.info("Downloading spaCy model '%s'...", SPACY_MODEL)
        try:
            spacy.cli.download(SPACY_MODEL)
            _spacy_nlp = spacy.load(SPACY_MODEL)
        except Exception as e:
            logger.warning("Could not download spaCy model '%s' (%s). Initializing blank 'en'.", SPACY_MODEL, e)
            _spacy_nlp = spacy.blank("en")
            if "sentencizer" not in _spacy_nlp.pipe_names:
                _spacy_nlp.add_pipe("sentencizer")

    return _spacy_nlp


@dataclass
class PreprocessedSentence:
    """Linguistic features for a single sentence.

    Attributes:
        original: The unmodified original sentence (critical for Phase 2).
        cleaned: Cleaned, normalized sentence.
        tokens: All word/punctuation tokens.
        tokens_without_stopwords: Content word tokens (stopwords & pure punctuation removed).
        lemmas: Base forms of the content word tokens.
        pos_tags: (token, Penn_Treebank_POS) tuples.
        categorized_pos: Filtered dictionary by grammatical category.
        entities: List of named entities extracted from this sentence.
        noun_chunks: Extracted noun phrases/chunks from this sentence.
    """
    original: str
    cleaned: str
    tokens: List[str] = field(default_factory=list)
    tokens_without_stopwords: List[str] = field(default_factory=list)
    lemmas: List[str] = field(default_factory=list)
    pos_tags: List[Tuple[str, str]] = field(default_factory=list)
    categorized_pos: Dict[str, List[str]] = field(default_factory=dict)
    entities: List[Dict[str, Any]] = field(default_factory=list)
    noun_chunks: List[str] = field(default_factory=list)


@dataclass
class PreprocessedDocument:
    """Standardized output of the entire NLP preprocessing step on a document."""
    raw_text: str
    cleaned_text: str
    sentences: List[PreprocessedSentence] = field(default_factory=list)
    total_sentences: int = 0
    all_tokens: List[str] = field(default_factory=list)
    all_lemmas: List[str] = field(default_factory=list)
    all_entities: List[Dict[str, Any]] = field(default_factory=list)
    all_noun_chunks: List[str] = field(default_factory=list)
    vocabulary: List[str] = field(default_factory=list)


class NLPPreprocessor:
    """Provides modular, robust NLP preprocessing using NLTK and spaCy."""

    def __init__(self, use_spacy: bool = True) -> None:
        """Initializes the preprocessor.

        Args:
            use_spacy: If True, uses spaCy for NER and POS tagging;
                       falls back gracefully to NLTK when appropriate.
        """
        _ensure_nltk_resources()
        self.use_spacy = use_spacy
        self._spacy = get_spacy_pipeline() if use_spacy else None
        self.stopwords = _nltk_stopwords or set()
        self.lemmatizer = _nltk_lemmatizer

    # -------------------------------------------------------------------------
    # A. Text Cleaning & Normalization
    # -------------------------------------------------------------------------
    def clean_text(self, text: str) -> str:
        """Cleans and normalizes text while preserving technical terms and syntax.

        - Normalizes Unicode characters (NFKC).
        - Replaces typographic quotes, dashes, and ellipsis with standard equivalents.
        - Preserves hyphens in compound words (e.g., 'domain-independent').
        - Preserves alphanumeric tokens, decimal points, percentages, and essential punctuation.
        - Removes unnecessary consecutive whitespace and extraneous control characters.

        Args:
            text: Raw document text string.

        Returns:
            Cleaned and normalized text.
        """
        if not text:
            return ""

        # Unicode normalization (NFKC decomposes compatibility chars and recomposes canonically)
        text = unicodedata.normalize("NFKC", text)

        # Standardize curly quotes and apostrophes
        text = re.sub(r"[\u2018\u2019\u201A\u201B`]", "'", text)
        text = re.sub(r"[\u201C\u201D\u201E\u201F]", '"', text)

        # Standardize dashes/hyphens
        text = re.sub(r"[\u2010\u2011\u2012\u2013\u2014\u2015\u2212]", "-", text)

        # Standardize ellipsis
        text = text.replace("…", "...")

        # Remove non-printable / control characters except newline and tab
        text = re.sub(r"[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]", " ", text)

        # Fix spacing around hyphens within words (e.g., "domain - independent" -> "domain-independent")
        text = re.sub(r"(\b\w+)\s*-\s*(\w+\b)", r"\1-\2", text)

        # Collapse excessive whitespace within lines while preserving paragraph breaks (\n\n)
        raw_paragraphs = re.split(r"\r?\n\s*\r?\n+", text.strip())
        cleaned_paragraphs: List[str] = []
        for para in raw_paragraphs:
            lines = []
            for line in para.splitlines():
                line_cleaned = re.sub(r"[ \t]+", " ", line).strip()
                if line_cleaned:
                    lines.append(line_cleaned)
            if lines:
                cleaned_paragraphs.append("\n".join(lines))

        cleaned_text = "\n\n".join(cleaned_paragraphs)
        return cleaned_text

    # -------------------------------------------------------------------------
    # B. Sentence Tokenization
    # -------------------------------------------------------------------------
    def tokenize_sentences(self, text: str) -> List[str]:
        """Splits text into individual sentence strings while preserving paragraph boundaries.

        Args:
            text: Input text string.

        Returns:
            List of sentence strings.
        """
        if not text or not text.strip():
            return []

        paragraphs = [p.strip() for p in re.split(r"\r?\n\s*\r?\n+", text.strip()) if p.strip()]
        all_sentences: List[str] = []

        for para in paragraphs:
            if self._spacy is not None and (
                "parser" in self._spacy.pipe_names or "sentencizer" in self._spacy.pipe_names
            ):
                doc = self._spacy(para)
                para_sents = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
                if para_sents:
                    all_sentences.extend(para_sents)
                    continue

            # Fallback to NLTK sent_tokenize
            import nltk
            try:
                all_sentences.extend([s.strip() for s in nltk.sent_tokenize(para) if s.strip()])
            except Exception:
                # Simple regex fallback
                para_sents = re.split(r"(?<=[.!?])\s+", para)
                all_sentences.extend([s.strip() for s in para_sents if s.strip()])

        return all_sentences

    # -------------------------------------------------------------------------
    # C. Word Tokenization
    # -------------------------------------------------------------------------
    def tokenize_words(self, sentence: str) -> List[str]:
        """Splits a sentence into individual word and punctuation tokens.

        Args:
            sentence: Input sentence string.

        Returns:
            List of token strings.
        """
        if not sentence or not sentence.strip():
            return []

        import nltk
        try:
            return nltk.word_tokenize(sentence)
        except Exception:
            # Tokenize words, preserving hyphenated terms
            return re.findall(r"\b[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*\b|[^\w\s]", sentence)

    # -------------------------------------------------------------------------
    # D. Stopword Removal
    # -------------------------------------------------------------------------
    def remove_stopwords(self, tokens: List[str]) -> List[str]:
        """Filters out common English stopwords and standalone punctuation tokens.

        Args:
            tokens: List of word tokens.

        Returns:
            List of content word tokens.
        """
        filtered = []
        for t in tokens:
            lowered = t.lower()
            # Retain alphanumeric content words, skip single punctuation and stopwords
            if re.search(r"[A-Za-z0-9]", t) and lowered not in self.stopwords:
                filtered.append(t)
        return filtered

    # -------------------------------------------------------------------------
    # E. Lemmatization
    # -------------------------------------------------------------------------
    def lemmatize_tokens(self, tokens: List[str]) -> List[str]:
        """Converts tokens to their base canonical lemma forms.

        Args:
            tokens: List of token strings.

        Returns:
            List of lemmatized strings.
        """
        if not tokens:
            return []

        if self.lemmatizer is not None:
            try:
                return [self.lemmatizer.lemmatize(t.lower()) for t in tokens]
            except LookupError as e:
                logger.warning("WordNet lemmatizer resource unavailable (%s). Falling back to lowercase.", e)

        return [t.lower() for t in tokens]

    # -------------------------------------------------------------------------
    # F. POS Tagging & Categorization
    # -------------------------------------------------------------------------
    def tag_pos(self, tokens: List[str]) -> List[Tuple[str, str]]:
        """Performs Part-of-Speech (POS) tagging on a list of tokens.

        Args:
            tokens: List of word tokens.

        Returns:
            List of (token, pos_tag) tuples using Penn Treebank tags.
        """
        if not tokens:
            return []

        import nltk
        try:
            return nltk.pos_tag(tokens)
        except Exception as e:
            logger.debug("NLTK pos_tag failed, falling back: %s", e)
            return [(t, "NN") for t in tokens]

    def categorize_pos(self, pos_tags: List[Tuple[str, str]]) -> Dict[str, List[str]]:
        """Categorizes tagged tokens into grammatical groups:

        - Nouns (NN, NNS)
        - Proper Nouns (NNP, NNPS)
        - Verbs (VB, VBD, VBG, VBN, VBP, VBZ)
        - Adjectives (JJ, JJR, JJS)
        - Adverbs (RB, RBR, RBS)

        Args:
            pos_tags: List of (word, tag) tuples.

        Returns:
            Dictionary mapping category names to lists of words.
        """
        categories: Dict[str, List[str]] = {
            "nouns": [],
            "proper_nouns": [],
            "verbs": [],
            "adjectives": [],
            "adverbs": [],
        }

        for word, tag in pos_tags:
            # Avoid categorizing pure punctuation
            if not re.search(r"\w", word):
                continue

            if tag in ("NNP", "NNPS"):
                categories["proper_nouns"].append(word)
            elif tag in ("NN", "NNS"):
                categories["nouns"].append(word)
            elif tag.startswith("VB"):
                categories["verbs"].append(word)
            elif tag.startswith("JJ"):
                categories["adjectives"].append(word)
            elif tag.startswith("RB"):
                categories["adverbs"].append(word)

        return categories

    # -------------------------------------------------------------------------
    # G. Named Entity Recognition (NER)
    # -------------------------------------------------------------------------
    def extract_entities(self, text: str) -> List[Dict[str, Any]]:
        """Extracts named entities using spaCy.

        Identifies:
        - Person (PERSON)
        - Organization (ORG)
        - Location (GPE, LOC)
        - Date (DATE)
        - Other relevant entities (EVENT, PRODUCT, NORP, etc.)

        Args:
            text: Sentence or document text.

        Returns:
            List of entity dictionaries: [{'text': ..., 'label': ..., 'start': ..., 'end': ...}].
        """
        if not text or not text.strip():
            return []

        entities: List[Dict[str, Any]] = []

        if self._spacy is not None and "ner" in self._spacy.pipe_names:
            doc = self._spacy(text)
            for ent in doc.ents:
                entities.append({
                    "text": ent.text.strip(),
                    "label": ent.label_,
                    "start": ent.start_char,
                    "end": ent.end_char,
                })
        else:
            # Fallback regex-based entity detector for common capitalized multi-word phrases and dates
            date_pattern = re.compile(
                r"\b(?:\d{1,2}(?:st|nd|rd|th)?\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}|\d{4})\b",
                re.IGNORECASE,
            )
            for match in date_pattern.finditer(text):
                entities.append({
                    "text": match.group(),
                    "label": "DATE",
                    "start": match.start(),
                    "end": match.end(),
                })

            # Capitalized noun phrases as possible proper entities
            proper_pattern = re.compile(r"\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b")
            for match in proper_pattern.finditer(text):
                phrase = match.group()
                if phrase.lower() not in self.stopwords and len(phrase) > 3:
                    entities.append({
                        "text": phrase,
                        "label": "PROPER_NAME",
                        "start": match.start(),
                        "end": match.end(),
                    })

        # Deduplicate overlapping or identical entities
        unique_entities: List[Dict[str, Any]] = []
        seen = set()
        for ent in entities:
            key = (ent["text"].lower(), ent["label"])
            if key not in seen:
                seen.add(key)
                unique_entities.append(ent)

        return unique_entities

    # -------------------------------------------------------------------------
    # H. Noun Chunk Extraction
    # -------------------------------------------------------------------------
    def extract_noun_chunks(self, text: str) -> List[str]:
        """Extracts noun phrases/chunks using spaCy noun_chunks with NLTK POS fallback.

        Args:
            text: Input sentence or document text.

        Returns:
            Deduplicated list of extracted noun chunk strings preserving first surface form.
        """
        if not text or not text.strip():
            return []

        raw_chunks: List[str] = []
        if self._spacy is not None and "parser" in self._spacy.pipe_names:
            doc = self._spacy(text)
            for chunk in doc.noun_chunks:
                # Skip pronoun-only chunks (e.g., "it", "they", "which") or chunks led by finite verbs
                if all(tok.pos_ == "PRON" for tok in chunk):
                    continue
                if chunk[0].pos_ == "VERB":
                    continue
                cleaned_chunk = " ".join(chunk.text.split()).strip(" '\"`.,;:!?()[]{}")
                cleaned_chunk = re.sub(r"^(the|a|an)\s+", "", cleaned_chunk, flags=re.IGNORECASE).strip(" '\"`.,;:!?")
                if len(cleaned_chunk) >= 2 and re.search(r"[A-Za-z]", cleaned_chunk):
                    raw_chunks.append(cleaned_chunk)
        else:
            # NLTK POS chunk fallback: optional adjective(s) + one or more nouns
            tokens = self.tokenize_words(text)
            pos_tags = self.tag_pos(tokens)
            current: List[str] = []
            for word, tag in pos_tags:
                if not re.search(r"[A-Za-z0-9]", word) or word.lower() in self.stopwords:
                    if current:
                        raw_chunks.append(" ".join(current))
                        current = []
                    continue
                if tag.startswith("NN"):
                    current.append(word)
                elif tag.startswith("JJ") and not current:
                    current.append(word)
                else:
                    if current:
                        raw_chunks.append(" ".join(current))
                        current = []
            if current:
                raw_chunks.append(" ".join(current))

        unique_chunks: List[str] = []
        seen: Set[str] = set()
        for ch in raw_chunks:
            key = ch.lower()
            if key not in seen and key not in self.stopwords:
                seen.add(key)
                unique_chunks.append(ch)
        return unique_chunks

    # -------------------------------------------------------------------------
    # Unified Processing Methods
    # -------------------------------------------------------------------------
    def preprocess_sentence(self, sentence_text: str) -> PreprocessedSentence:
        """Processes a single sentence through the full NLP chain."""
        original = sentence_text.strip()
        cleaned = self.clean_text(original)
        tokens = self.tokenize_words(cleaned)
        content_tokens = self.remove_stopwords(tokens)
        lemmas = self.lemmatize_tokens(content_tokens)
        pos_tags = self.tag_pos(tokens)
        categorized = self.categorize_pos(pos_tags)
        entities = self.extract_entities(original)
        noun_chunks = self.extract_noun_chunks(original)

        return PreprocessedSentence(
            original=original,
            cleaned=cleaned,
            tokens=tokens,
            tokens_without_stopwords=content_tokens,
            lemmas=lemmas,
            pos_tags=pos_tags,
            categorized_pos=categorized,
            entities=entities,
            noun_chunks=noun_chunks,
        )

    def process_text(self, raw_text: str) -> PreprocessedDocument:
        """Processes full raw text into a PreprocessedDocument."""
        cleaned_text = self.clean_text(raw_text)
        sentence_strings = self.tokenize_sentences(cleaned_text)

        processed_sentences: List[PreprocessedSentence] = []
        all_tokens: List[str] = []
        all_lemmas: List[str] = []
        all_entities_list: List[Dict[str, Any]] = []
        all_noun_chunks_list: List[str] = []
        seen_entities = set()
        seen_chunks = set()

        for s_text in sentence_strings:
            p_sent = self.preprocess_sentence(s_text)
            processed_sentences.append(p_sent)
            all_tokens.extend(p_sent.tokens)
            all_lemmas.extend(p_sent.lemmas)

            for ent in p_sent.entities:
                ent_key = (ent["text"].lower(), ent["label"])
                if ent_key not in seen_entities:
                    seen_entities.add(ent_key)
                    all_entities_list.append(ent)

            for ch in p_sent.noun_chunks:
                ch_key = ch.lower()
                if ch_key not in seen_chunks:
                    seen_chunks.add(ch_key)
                    all_noun_chunks_list.append(ch)

        vocabulary = sorted(list(set(all_lemmas)))

        return PreprocessedDocument(
            raw_text=raw_text,
            cleaned_text=cleaned_text,
            sentences=processed_sentences,
            total_sentences=len(processed_sentences),
            all_tokens=all_tokens,
            all_lemmas=all_lemmas,
            all_entities=all_entities_list,
            all_noun_chunks=all_noun_chunks_list,
            vocabulary=vocabulary,
        )
