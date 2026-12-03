"""Distractor Generation Module for QuizGen AI (Phase 3).

Generates plausible, contextually relevant, but factually incorrect distractors (foils):
- Multi-source candidate generation:
  1. WordNet co-hyponyms (sister terms sharing common hypernyms)
  2. spaCy document-level noun chunks and technical concepts
  3. Phase 1 TF-IDF document keywords and entity candidates
- Deep semantic similarity using Sentence Transformers (`all-MiniLM-L6-v2`)
- Multi-tier filtering:
  * Eliminates exact matches and lexical synonyms
  * Filters out candidates supported as correct answers in context
  * Filters out grammatical mismatches and arbitrary unrelated terms
- Semantic ranking to select the top 3 most plausible distractors
- Fail-safe: Returns failure status if 3 reliable distractors cannot be validated
"""

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union
import re

from nltk.corpus import wordnet as wn
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import spacy
from spacy.language import Language

from src.config import (
    DEFAULT_EMBEDDING_MODEL,
    MAX_DISTRACTOR_SIMILARITY,
    MIN_DISTRACTOR_SIMILARITY,
    NUM_DISTRACTORS_REQUIRED,
    SPACY_MODEL,
    get_logger,
)

logger = get_logger("DistractorGenerator")

GENERIC_HYPERNYM_BLACKLIST = {
    "entity", "physical entity", "abstraction", "abstract entity", "object",
    "whole", "unit", "matter", "thing", "attribute", "property", "state",
    "psychological feature", "cognition", "content", "group", "grouping",
    "act", "action", "event", "phenomenon", "process", "relation", "part",
    "substance", "material", "artifact", "artefact", "instrumentality",
}

OVERLY_BROAD_TERMS = {
    "science", "system", "systems", "process", "processes", "field",
    "discipline", "area", "study", "concept", "topic", "subject",
    "method", "methods", "technique", "technology", "thing", "example",
    "part", "form", "type", "kind", "way", "object", "activity",
    "cognition", "computing", "lecture", "notes", "lecture notes",
    "college educational", "educational lecture", "quizgen", "quizgen ai",
    "require", "information", "knowledge", "work", "theory",
}

FILTER_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
    "of", "in", "on", "at", "to", "for", "from", "by", "with", "about",
    "as", "into", "like", "through", "after", "over", "between", "out",
    "against", "during", "without", "before", "under", "around", "among",
    "and", "or", "but", "if", "that", "this", "these", "those", "which",
    "what", "who", "whom", "whose", "where", "when", "why", "how", "does",
    "do", "did", "can", "could", "will", "would", "should", "may", "might",
}


@dataclass
class ScoredDistractor:
    """Represents an evaluated and scored distractor candidate."""

    text: str
    normalized: str
    source: str  # "wordnet", "document_concept", "keyword"
    similarity_score: float
    is_valid: bool
    rejection_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Converts to dictionary representation."""
        return asdict(self)


@dataclass
class DistractorResult:
    """Structured response containing generated distractors."""

    correct_answer: str
    distractors: List[str]
    status: str  # "success" or "insufficient_distractors"
    message: Optional[str] = None
    all_candidates: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Converts to dictionary matching Phase 3 schema."""
        return {
            "correct_answer": self.correct_answer,
            "distractors": self.distractors,
            "status": self.status,
            "message": self.message,
        }


class DistractorGenerator:
    """Generates, filters, and ranks MCQ distractors using hybrid NLP and neural embeddings."""

    def __init__(
        self,
        embedding_model_name: str = DEFAULT_EMBEDDING_MODEL,
        spacy_nlp: Optional[Language] = None,
        min_similarity: float = MIN_DISTRACTOR_SIMILARITY,
        max_similarity: float = MAX_DISTRACTOR_SIMILARITY,
    ) -> None:
        """Initializes the distractor generator.

        Args:
            embedding_model_name: Pretrained SentenceTransformer checkpoint.
            spacy_nlp: Optional spaCy language pipeline.
            min_similarity: Minimum cosine similarity threshold (relevance floor).
            max_similarity: Maximum cosine similarity threshold (synonym ceiling).
        """
        self.min_similarity = min_similarity
        self.max_similarity = max_similarity

        # Initialize spaCy
        if spacy_nlp is not None:
            self.nlp = spacy_nlp
        else:
            try:
                self.nlp = spacy.load(SPACY_MODEL)
            except Exception:
                self.nlp = spacy.blank("en")

        # Initialize SentenceTransformer
        self.embedding_model = None
        logger.info("Initializing SentenceTransformer with '%s'...", embedding_model_name)
        try:
            from sentence_transformers import SentenceTransformer
            # Try loading cached model with local_files_only=True to prevent network checks
            try:
                self.embedding_model = SentenceTransformer(embedding_model_name, local_files_only=True)
            except Exception:
                self.embedding_model = SentenceTransformer(embedding_model_name)
            logger.info("SentenceTransformer successfully loaded.")
        except Exception as e:
            logger.warning("Could not load SentenceTransformer directly: %s. Using TF-IDF fallback.", e)

    @staticmethod
    def normalize(text: str) -> str:
        """Normalizes string for comparison and deduplication."""
        text = text.lower().strip()
        text = re.sub(r"[^\w\s-]", "", text)
        return " ".join(text.split())

    @staticmethod
    def _simple_lemma_key(norm_text: str) -> str:
        """Creates a lightweight morphological key (handles regular plurals/singulars)."""
        words = norm_text.split()
        stemmed = []
        for w in words:
            if len(w) > 4 and w.endswith("ies"):
                stemmed.append(w[:-3] + "y")
            elif len(w) > 4 and w.endswith("es") and not w.endswith(("ses", "xes", "zes")):
                stemmed.append(w[:-1])
            elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
                stemmed.append(w[:-1])
            else:
                stemmed.append(w)
        return " ".join(stemmed)

    @staticmethod
    def _is_heading_fragment(text: str) -> bool:
        """Detects section headers, titles, or lecture-note labels inside distractor candidates."""
        clean = (text or "").strip()
        if not clean:
            return True
        if re.search(
            r"^(?:chapter|section|unit|module|part|lecture|appendix|page)\s+\d+",
            clean,
            re.IGNORECASE,
        ):
            return True
        if re.search(r"\b(?:lecture notes|study guide|table of contents|chapter \d+)\b", clean, re.IGNORECASE):
            return True
        return False

    def _is_isolated_modifier(self, text: str, reference_text: str = "") -> bool:
        """Detects single-word adjectives/modifiers (e.g. 'Atomic', 'Cellular') masquerading as nouns."""
        norm = self.normalize(text)
        words = norm.split()
        if len(words) != 1 or not re.fullmatch(r"[a-z]{3,}", norm):
            return False

        # 1. WordNet POS balance check: zero noun synsets and has adjective/adverb synsets
        try:
            if not wn.synsets(norm, pos=wn.NOUN) and (wn.synsets(norm, pos=wn.ADJ) or wn.synsets(norm, pos=wn.ADV)):
                return True
        except LookupError:
            pass

        # 2. Contextual POS check via spaCy: if every occurrence in reference_text is ADJ/amod
        nlp_pipe = getattr(self, "nlp", None)
        if nlp_pipe is not None and reference_text:
            doc = nlp_pipe(reference_text[:6000])
            pos_tags = [tok.pos_ for tok in doc if tok.text.lower() == norm]
            if pos_tags and all(p in ("ADJ", "ADV") for p in pos_tags):
                return True

        return False

    _POLYSEMOUS_TECH_HEADS = {
        "network", "networks", "system", "systems",
        "intelligence", "processing", "computing", "model", "models",
        "algorithm", "algorithms", "theory", "method", "methods",
    }

    def _lookup_noun_synsets(self, answer: str) -> List[Any]:
        """Looks up WordNet noun synsets with guarded 2-word head fallback."""
        ans_norm = self.normalize(answer)
        clean_word = ans_norm.replace(" ", "_")
        synsets = wn.synsets(clean_word, pos=wn.NOUN)
        if not synsets and " " in answer:
            words = answer.strip().split()
            last_word = words[-1].lower()
            if (
                len(words) == 2
                and last_word not in OVERLY_BROAD_TERMS
                and last_word not in self._POLYSEMOUS_TECH_HEADS
            ):
                synsets = wn.synsets(last_word, pos=wn.NOUN)
        return synsets

    def get_wordnet_cohyponyms(self, answer: str, max_candidates: int = 15) -> List[str]:
        """Finds co-hyponyms (sister concepts under the same hypernym) via WordNet.

        Example:
            'chloroplast' -> Hypernym 'plastid' -> Co-hyponyms: 'chromoplast', 'leucoplast'
            'oxygen' -> Hypernym 'gas' -> Co-hyponyms: 'nitrogen', 'hydrogen', 'helium'
        """
        candidates: Set[str] = set()
        ans_norm = self.normalize(answer)

        try:
            synsets = self._lookup_noun_synsets(answer)
        except LookupError as e:
            logger.warning("WordNet corpus unavailable for co-hyponyms (%s). Skipping WordNet lookup.", e)
            return []

        if not synsets:
            return []

        for syn in synsets[:3]:  # Top 3 most frequent senses
            for hypernym in syn.hypernyms():
                for sibling in hypernym.hyponyms():
                    if sibling != syn:
                        for lemma in sibling.lemmas():
                            cand = lemma.name().replace("_", " ").title()
                            if self.normalize(cand) != ans_norm:
                                candidates.add(cand)
                                if len(candidates) >= max_candidates:
                                    return list(candidates)

        return list(candidates)

    def get_wordnet_hypernyms_and_hyponyms(
        self,
        answer: str,
        max_candidates: int = 12,
    ) -> List[str]:
        """Finds non-generic hypernyms and specific hyponyms via WordNet."""
        candidates: Set[str] = set()
        ans_norm = self.normalize(answer)
        ans_synonyms = self.get_wordnet_synonyms(answer)

        try:
            synsets = self._lookup_noun_synsets(answer)
        except LookupError as e:
            logger.warning("WordNet corpus unavailable for hypernyms/hyponyms (%s).", e)
            return []

        if not synsets:
            return []

        for syn in synsets[:2]:
            # Hyponyms (sub-types / specific sister concepts)
            for hypo in syn.hyponyms()[:8]:
                for lemma in hypo.lemmas():
                    cand_raw = lemma.name().replace("_", " ")
                    cand_norm = self.normalize(cand_raw)
                    if (
                        cand_norm
                        and cand_norm != ans_norm
                        and cand_norm not in ans_synonyms
                        and ans_norm not in cand_norm
                        and cand_norm not in ans_norm
                    ):
                        candidates.add(cand_raw.title())
                        if len(candidates) >= max_candidates:
                            return list(candidates)

            # Selective immediate hypernyms (exclude overly generic/shallow categories)
            for hyper in syn.hypernyms()[:3]:
                if hyper.min_depth() <= 3:
                    continue
                for lemma in hyper.lemmas():
                    cand_raw = lemma.name().replace("_", " ")
                    cand_norm = self.normalize(cand_raw)
                    if (
                        cand_norm
                        and cand_norm != ans_norm
                        and cand_norm not in GENERIC_HYPERNYM_BLACKLIST
                        and cand_norm not in OVERLY_BROAD_TERMS
                        and cand_norm not in ans_synonyms
                        and ans_norm not in cand_norm
                    ):
                        candidates.add(cand_raw.title())
                        if len(candidates) >= max_candidates:
                            return list(candidates)

        return list(candidates)

    def get_wordnet_synonyms(self, word: str) -> Set[str]:
        """Collects all known WordNet synonyms for a word to prevent near-synonym distractors."""
        synonyms: Set[str] = set()
        clean_word = self.normalize(word).replace(" ", "_")
        if not clean_word:
            return synonyms
        try:
            for syn in wn.synsets(clean_word):
                for lemma in syn.lemmas():
                    syn_name = self.normalize(lemma.name().replace("_", " "))
                    if syn_name:
                        synonyms.add(syn_name)
        except LookupError as e:
            logger.warning("WordNet corpus unavailable for synonym check (%s).", e)
        return synonyms

    def are_wordnet_synonyms(self, term_a: str, term_b: str) -> bool:
        """Checks bidirectional WordNet synonymy between two terms."""
        norm_a = self.normalize(term_a)
        norm_b = self.normalize(term_b)
        if not norm_a or not norm_b:
            return False
        if norm_a == norm_b:
            return True
        syns_a = self.get_wordnet_synonyms(norm_a)
        if norm_b in syns_a:
            return True
        syns_b = self.get_wordnet_synonyms(norm_b)
        return norm_a in syns_b

    def classify_semantic_category(self, text: str, context: str = "") -> str:
        """Classifies an answer or candidate into a coarse semantic category."""
        clean = " ".join((text or "").split()).strip(" '\"`.,;:!?")
        if not clean:
            return "CONCEPT"

        if re.fullmatch(r"(?:1[0-9]{3}|20[0-9]{2})", clean):
            return "YEAR"

        if re.search(
            r"\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\b"
            r"|\b\d{1,2}(?:st|nd|rd|th)?\s+century\b|\b(?:1[0-9]{3}|20[0-9]{2})s\b",
            clean,
            re.IGNORECASE,
        ):
            return "DATE"

        if re.fullmatch(
            r"(?:about\s+|approximately\s+|over\s+|under\s+)?"
            r"[-+]?\d+(?:,\d{3})*(?:\.\d+)?(?:\s*(?:%|percent|km|m|cm|mm|kg|g|mg|days|years|hours|minutes|seconds|million|billion))?",
            clean,
            re.IGNORECASE,
        ):
            return "NUMERIC"

        # Check WordNet to avoid falsely tagging common lowercase scientific nouns (e.g. 'Oxygen') as PERSON/ORG
        is_common_noun = False
        try:
            wn_syns = wn.synsets(clean.lower().replace(" ", "_"), pos=wn.NOUN)
            if wn_syns:
                # If none of the top synsets are people/places, it's likely a domain concept
                lexnames = {s.lexname() for s in wn_syns[:2]}
                if not lexnames.intersection({"noun.person", "noun.location"}):
                    is_common_noun = True
        except LookupError:
            pass

        nlp_pipe = getattr(self, "nlp", None)
        if nlp_pipe is not None:
            if context:
                ctx_doc = nlp_pipe(context[:4000])
                for ent in ctx_doc.ents:
                    if ent.text.strip().lower() == clean.lower():
                        if ent.label_ == "PERSON" and not is_common_noun:
                            return "PERSON"
                        if ent.label_ in ("GPE", "LOC", "FAC"):
                            return "LOCATION"
                        if ent.label_ == "ORG" and not is_common_noun and len(clean.split()) >= 2:
                            return "ORG"
                        if ent.label_ in ("DATE", "TIME"):
                            return "DATE"
                        if ent.label_ in ("CARDINAL", "QUANTITY", "PERCENT", "MONEY", "ORDINAL"):
                            return "NUMERIC"

            # Without sentence context, only trust full-span NER on multi-word proper entities
            if len(clean.split()) >= 2 and not is_common_noun:
                cand_doc = nlp_pipe(clean)
                for ent in cand_doc.ents:
                    if ent.text.strip().lower() == clean.lower():
                        if ent.label_ == "PERSON":
                            return "PERSON"
                        if ent.label_ in ("GPE", "LOC", "FAC"):
                            return "LOCATION"
                        if ent.label_ == "ORG":
                            return "ORG"
                        if ent.label_ in ("DATE", "TIME"):
                            return "DATE"
                        if ent.label_ in ("CARDINAL", "QUANTITY", "PERCENT", "MONEY", "ORDINAL"):
                            return "NUMERIC"

        return "CONCEPT"

    @staticmethod
    def _matches_acronym_or_context_alias(term_a: str, term_b: str, context: str = "") -> bool:
        """Detects acronym/alias equivalence such as 'AI' <-> 'Artificial Intelligence'."""
        norm_a = DistractorGenerator.normalize(term_a)
        norm_b = DistractorGenerator.normalize(term_b)
        wa = [w for w in norm_a.split() if w]
        wb = [w for w in norm_b.split() if w]
        if len(wa) == 1 and len(wb) >= 2 and 2 <= len(wa[0]) <= 6:
            if wa[0] == "".join(w[0] for w in wb):
                return True
        if len(wb) == 1 and len(wa) >= 2 and 2 <= len(wb[0]) <= 6:
            if wb[0] == "".join(w[0] for w in wa):
                return True
        if context:
            ctx_low = context.lower()
            if re.search(rf"\b{re.escape(norm_a)}\s*\(\s*{re.escape(norm_b)}\s*\)", ctx_low):
                return True
            if re.search(rf"\b{re.escape(norm_b)}\s*\(\s*{re.escape(norm_a)}\s*\)", ctx_low):
                return True
        return False

    @staticmethod
    def _extract_numeric_value(text: str) -> Optional[float]:
        """Extracts leading numeric value for exact numerical equivalence checks."""
        m = re.fullmatch(r"(?:about\s+|approximately\s+)?([-+]?\d+(?:,\d{3})*(?:\.\d+)?)\s*(?:%|percent)?", text.strip(), re.IGNORECASE)
        if not m:
            return None
        try:
            return float(m.group(1).replace(",", ""))
        except ValueError:
            return None

    def get_same_category_document_candidates(
        self,
        document_text: str,
        target_answer: str,
        target_category: str,
        max_candidates: int = 20,
    ) -> List[str]:
        """Extracts same-category candidates (numbers, years, dates, people, locations, orgs)."""
        if not document_text or not document_text.strip():
            return []

        ans_norm = self.normalize(target_answer)
        ans_num = self._extract_numeric_value(target_answer)
        candidates: List[str] = []
        seen: Set[str] = set()

        def register(val: str) -> None:
            cleaned = " ".join(val.split()).strip(" '\"`.,;:!?")
            norm = self.normalize(cleaned)
            if not norm or norm == ans_norm or norm in seen:
                return
            cand_num = self._extract_numeric_value(cleaned)
            if ans_num is not None and cand_num is not None and ans_num == cand_num:
                return
            seen.add(norm)
            candidates.append(cleaned)

        nlp_pipe = getattr(self, "nlp", None)
        doc = nlp_pipe(document_text[:10000]) if nlp_pipe is not None else None

        if target_category == "YEAR":
            for m in re.finditer(r"\b(?:1[0-9]{3}|20[0-9]{2})\b", document_text):
                register(m.group(0))
        elif target_category == "DATE":
            if doc is not None:
                for ent in doc.ents:
                    if ent.label_ == "DATE":
                        register(ent.text)
            for m in re.finditer(r"\b(?:1[0-9]{3}|20[0-9]{2})s?\b", document_text):
                register(m.group(0))
        elif target_category == "NUMERIC":
            if doc is not None:
                for ent in doc.ents:
                    if ent.label_ in ("CARDINAL", "QUANTITY", "PERCENT", "MONEY", "ORDINAL"):
                        register(ent.text)
            for m in re.finditer(
                r"\b\d+(?:\.\d+)?(?:\s*(?:%|percent|km|m|cm|mm|kg|g|mg|days|years|hours|minutes|seconds|million|billion))?\b",
                document_text,
                re.IGNORECASE,
            ):
                register(m.group(0))
        elif target_category in ("PERSON", "LOCATION", "ORG") and doc is not None:
            target_labels = {
                "PERSON": ("PERSON",),
                "LOCATION": ("GPE", "LOC", "FAC"),
                "ORG": ("ORG",),
            }[target_category]
            for ent in doc.ents:
                if ent.label_ in target_labels:
                    register(ent.text)

        return candidates[:max_candidates]

    def get_spacy_document_candidates(
        self,
        document_text: str,
        target_answer: str,
        max_candidates: int = 20,
    ) -> List[str]:
        """Extracts technical noun phrases and concepts from non-heading document text."""
        if not document_text or not document_text.strip():
            return []

        nlp_pipe = getattr(self, "nlp", None)
        if nlp_pipe is None:
            return []

        # Exclude standalone headings/titles/page numbers so headings don't pollute distractors
        from src.nlp.question_quality import is_heading_or_non_educational_line

        paras = [p.strip() for p in re.split(r"\r?\n\s*\r?\n+", document_text.strip()) if p.strip()]
        filtered_paras = [p for p in paras if not is_heading_or_non_educational_line(p)]
        effective_text = "\n\n".join(filtered_paras) if filtered_paras else document_text

        doc = nlp_pipe(effective_text[:10000])  # Cap at 10,000 chars for efficiency
        candidates: Set[str] = set()
        ans_norm = self.normalize(target_answer)

        # 1. Named entities
        for ent in doc.ents:
            if ent.label_ not in ("DATE", "TIME", "PERCENT", "MONEY", "CARDINAL"):
                cleaned = " ".join(ent.text.split()).strip(" '\"`.,;:!?")
                cleaned = re.sub(r"^(the|a|an)\s+", "", cleaned, flags=re.IGNORECASE).strip()
                if self.normalize(cleaned) != ans_norm and len(cleaned) >= 3 and "'" not in ent.text[:1]:
                    candidates.add(cleaned.title())

        # 2. Multi-word noun chunks
        for chunk in doc.noun_chunks:
            if chunk[0].pos_ == "VERB":
                continue
            cleaned = " ".join(chunk.text.split()).strip(" '\"`.,;:!?")
            cleaned = re.sub(r"^(the|a|an)\s+", "", cleaned, flags=re.IGNORECASE).strip()
            norm = self.normalize(cleaned)
            if (
                norm != ans_norm
                and 3 <= len(norm) <= 45
                and not any(t.is_stop for t in chunk)
                and "'" not in chunk.text[:1]
            ):
                candidates.add(cleaned.title())

        return list(candidates)[:max_candidates]

    def compute_similarity(self, query: str, candidates: List[str]) -> List[float]:
        """Computes cosine similarity between query and candidate options."""
        if not candidates:
            return []

        if self.embedding_model is not None:
            try:
                query_emb = self.embedding_model.encode([query], convert_to_numpy=True)
                cand_embs = self.embedding_model.encode(candidates, convert_to_numpy=True)
                sims = cosine_similarity(query_emb, cand_embs)[0]
                return [round(float(s), 4) for s in sims]
            except Exception as e:
                logger.warning("Embedding encoding failed (%s). Falling back to lexical scoring.", e)

        # Fallback lexical Jaccard token overlap
        query_tokens = set(self.normalize(query).split())
        scores = []
        for c in candidates:
            c_tokens = set(self.normalize(c).split())
            union = query_tokens.union(c_tokens)
            score = len(query_tokens.intersection(c_tokens)) / max(len(union), 1)
            scores.append(round(float(score), 4))
        return scores

    def filter_and_rank_candidates(
        self,
        raw_candidates: List[Tuple[str, str]],  # (candidate_text, source)
        correct_answer: str,
        context: str,
        question: str,
        top_k: int = NUM_DISTRACTORS_REQUIRED,
        exclude_candidates: Optional[List[str]] = None,
        min_similarity_override: Optional[float] = None,
    ) -> Tuple[List[str], List[ScoredDistractor]]:
        """Filters invalid distractors and ranks the remainder by semantic suitability.

        Filters:
        1. Exact, normalized, and morphological/lemma identity with correct answer
        2. Bidirectional WordNet synonyms of correct answer
        3. Candidates appearing directly inside the normalized question stem (prevents stem leakage)
        4. Candidates explicitly equated/paired with the correct answer in source context
        5. Overly similar candidates (cosine similarity > max_similarity)
        6. Overly dissimilar / irrelevant candidates (cosine similarity < min_similarity)
        7. Excluded candidates & inter-distractor duplicate or substring redundancy
        """
        ans_norm = self.normalize(correct_answer)
        ans_lemma = self._simple_lemma_key(ans_norm)
        ans_num = self._extract_numeric_value(correct_answer)
        target_category = self.classify_semantic_category(correct_answer, context)
        ans_synonyms = self.get_wordnet_synonyms(correct_answer)
        ctx_norm = self.normalize(context)
        q_norm = self.normalize(question)
        q_content_tokens = {
            t for t in q_norm.split()
            if t not in FILTER_STOPWORDS and len(t) >= 3
        }
        excluded_norms = {self.normalize(x) for x in (exclude_candidates or []) if self.normalize(x)}
        effective_min_sim = (
            min_similarity_override if min_similarity_override is not None else self.min_similarity
        )
        # Same-category dates/numbers from the same document have naturally wider cosine spread
        if target_category in ("YEAR", "DATE", "NUMERIC"):
            effective_min_sim = min(effective_min_sim, 0.05)

        # Deduplicate raw candidate texts by normalized & lemma key, suppressing unigram keywords
        # that are already subsumed by multi-word domain phrases in the candidate pool.
        multi_word_norms = [
            self.normalize(t) for t, _ in raw_candidates if len(self.normalize(t).split()) >= 2
        ]
        unique_cands: Dict[str, Tuple[str, str]] = {}
        seen_lemmas: Set[str] = {ans_lemma} if ans_lemma else set()
        for text, src in raw_candidates:
            clean_text = text.strip()
            norm = self.normalize(clean_text)
            lemma_k = self._simple_lemma_key(norm)
            if (
                src == "keyword"
                and len(norm.split()) == 1
                and any(re.search(rf"\b{re.escape(norm)}\b", mw) for mw in multi_word_norms)
            ):
                continue
            if (
                norm
                and norm != ans_norm
                and norm not in excluded_norms
                and norm not in unique_cands
                and lemma_k not in seen_lemmas
            ):
                unique_cands[norm] = (clean_text, src)
                seen_lemmas.add(lemma_k)

        candidate_list = list(unique_cands.values())
        if not candidate_list:
            return [], []

        candidate_texts = [item[0] for item in candidate_list]
        candidate_sources = [item[1] for item in candidate_list]

        # Compute semantic similarities relative to the target question + answer context
        query_representation = f"{question} {correct_answer}"
        similarities = self.compute_similarity(query_representation, candidate_texts)

        evaluated: List[ScoredDistractor] = []

        for text, src, sim in zip(candidate_texts, candidate_sources, similarities):
            norm = self.normalize(text)
            lemma_k = self._simple_lemma_key(norm)
            cand_num = self._extract_numeric_value(text)
            cand_category = self.classify_semantic_category(text, context)
            cand_content_tokens = [t for t in norm.split() if t not in FILTER_STOPWORDS and len(t) >= 3]
            rejection_reason = None

            # Check 0: Semantic category compatibility
            if target_category == "YEAR" and cand_category not in ("YEAR", "DATE"):
                rejection_reason = f"Category mismatch: expected year/date distractor, got {cand_category}."
            elif target_category == "DATE" and cand_category not in ("DATE", "YEAR"):
                rejection_reason = f"Category mismatch: expected date distractor, got {cand_category}."
            elif target_category == "NUMERIC" and cand_category != "NUMERIC":
                rejection_reason = f"Category mismatch: expected numeric distractor, got {cand_category}."
            elif target_category == "PERSON" and cand_category != "PERSON":
                rejection_reason = f"Category mismatch: expected person distractor, got {cand_category}."
            elif target_category == "LOCATION" and cand_category != "LOCATION" and src not in ("wordnet", "wordnet_relation"):
                rejection_reason = f"Category mismatch: expected location distractor, got {cand_category}."
            elif target_category == "CONCEPT" and cand_category in ("YEAR", "DATE", "NUMERIC", "PERSON", "LOCATION"):
                rejection_reason = f"Category mismatch: {cand_category.lower()} candidate '{text}' for concept answer."

            # Check 1: Identity / numerical / morphological / acronym equivalence with answer
            elif (
                norm == ans_norm
                or (ans_lemma and lemma_k == ans_lemma)
                or (ans_num is not None and cand_num is not None and ans_num == cand_num)
                or self._matches_acronym_or_context_alias(correct_answer, text, context)
            ):
                rejection_reason = "Equivalent, acronym, or morphological variant of correct answer."

            # Check 2: Bidirectional WordNet synonym check
            elif norm in ans_synonyms or self.are_wordnet_synonyms(correct_answer, text):
                rejection_reason = "Lexical synonym of correct answer."

            # Check 3: Near-identical substring containment with answer (skip for pure numeric strings e.g. '2' vs '20')
            elif target_category not in ("NUMERIC", "YEAR") and (norm in ans_norm or ans_norm in norm):
                rejection_reason = "Substring overlap with correct answer."

            # Check 4: Candidate appears directly in the normalized question stem
            elif re.search(r"\b" + re.escape(norm) + r"\b", q_norm) or (
                len(cand_content_tokens) >= 2 and all(t in q_content_tokens for t in cand_content_tokens)
            ):
                rejection_reason = "Candidate appears in the question stem."

            # Check 5: Candidate explicitly equated or co-listed as an equivalent/co-answer in context
            elif (
                any(
                    pat in ctx_norm
                    for pat in (
                        f"{ans_norm} or {norm}",
                        f"{norm} or {ans_norm}",
                        f"{ans_norm} also known as {norm}",
                        f"{norm} also known as {ans_norm}",
                        f"{ans_norm} also called {norm}",
                        f"{norm} also called {ans_norm}",
                        f"{ans_norm} i e {norm}",
                        f"{norm} i e {ans_norm}",
                    )
                )
                or (
                    target_category not in ("NUMERIC", "YEAR")
                    and (
                        re.search(rf"\b{re.escape(ans_norm)}\b\s*(?:,|and)\s*\b{re.escape(norm)}\b", ctx_norm)
                        or re.search(rf"\b{re.escape(norm)}\b\s*(?:,|and)\s*\b{re.escape(ans_norm)}\b", ctx_norm)
                    )
                )
            ):
                rejection_reason = "Appears as an equivalent or co-listed answer term in source context."

            # Check 5b: Overly broad or boilerplate generic nouns, document headings, or isolated modifiers
            elif norm in OVERLY_BROAD_TERMS or self._is_heading_fragment(text):
                rejection_reason = f"Candidate '{text}' is too broad or a document heading fragment."
            elif (
                target_category not in ("NUMERIC", "YEAR", "DATE")
                and not self._is_isolated_modifier(correct_answer, context)
                and self._is_isolated_modifier(text, getattr(self, "_active_document_text", "") or context)
            ):
                rejection_reason = f"Candidate '{text}' is an isolated adjective/modifier rather than a standalone concept."

            # Check 6: Similarity ceiling (allow higher sim ceiling for distinct numbers/years since embeddings cluster numbers tightly)
            elif sim > (0.95 if target_category in ("YEAR", "DATE", "NUMERIC") else self.max_similarity):
                rejection_reason = f"Similarity too high ({sim:.2f})."

            # Check 7: Similarity floor (prevents completely unrelated words)
            elif sim < effective_min_sim:
                rejection_reason = f"Similarity too low ({sim:.2f} < {effective_min_sim})."

            is_valid = rejection_reason is None
            evaluated.append(
                ScoredDistractor(
                    text=text,
                    normalized=norm,
                    source=src,
                    similarity_score=sim,
                    is_valid=is_valid,
                    rejection_reason=rejection_reason,
                )
            )

        # Filter valid candidates
        valid_candidates = [e for e in evaluated if e.is_valid]

        # Rank candidates closest to ideal semantic sweet spot (0.55)
        # Prefer WordNet co-hyponyms and sibling document concepts over generic/context fragments
        def ranking_key(item: ScoredDistractor) -> float:
            target_sweet_spot = 0.55
            distance = abs(item.similarity_score - target_sweet_spot)
            source_bonus = 0.0
            if item.source == "same_category":
                source_bonus = 0.08
            elif item.source == "wordnet":
                source_bonus = 0.06
            elif item.source == "document_concept":
                source_bonus = 0.03
            elif item.source == "wordnet_relation":
                source_bonus = -0.05
            elif item.source == "context_entity":
                source_bonus = -0.06
            return distance - source_bonus

        valid_candidates.sort(key=ranking_key)

        # Select top k with mutual diversity (no substring, lemma-root, acronym, or synonym collisions)
        selected_distractors: List[str] = []
        selected_norms: Set[str] = set()
        selected_lemmas: Set[str] = set()

        for cand in valid_candidates:
            cand_lemma = self._simple_lemma_key(cand.normalized)
            if any(cand.normalized in sn or sn in cand.normalized for sn in selected_norms):
                continue
            if any(
                (cand_lemma in sl or sl in cand_lemma) and min(len(cand_lemma), len(sl)) >= 5
                for sl in selected_lemmas
            ):
                continue
            if any(self._matches_acronym_or_context_alias(cand.text, prev, context) for prev in selected_distractors):
                continue
            if any(self.are_wordnet_synonyms(cand.text, prev) for prev in selected_distractors):
                continue

            selected_distractors.append(cand.text)
            selected_norms.add(cand.normalized)
            selected_lemmas.add(cand_lemma)

            if len(selected_distractors) == top_k:
                break

        return selected_distractors, evaluated

    def generate_distractors(
        self,
        correct_answer: str,
        context: str,
        question: str,
        document_text: Optional[str] = None,
        phase1_keywords: Optional[List[str]] = None,
        num_distractors: int = NUM_DISTRACTORS_REQUIRED,
        exclude_candidates: Optional[List[str]] = None,
        include_hypernyms_hyponyms: bool = True,
        min_similarity_override: Optional[float] = None,
    ) -> DistractorResult:
        """Orchestrates candidate generation, filtering, ranking, and validation.

        Args:
            correct_answer: The validated target answer.
            context: The context sentence or passage.
            question: The generated question text.
            document_text: Optional broader document text for contextual mining.
            phase1_keywords: Optional Phase 1 TF-IDF keywords.
            num_distractors: Number of distractors required (default: 3).
            exclude_candidates: Optional list of candidate strings to skip.
            include_hypernyms_hyponyms: Include WordNet hypernym/hyponym relations.
            min_similarity_override: Optional lowered similarity floor during retries.

        Returns:
            DistractorResult containing selected distractors or explicit failure status.
        """
        raw_candidates: List[Tuple[str, str]] = []
        self._active_document_text = document_text or ""
        target_category = self.classify_semantic_category(correct_answer, context)

        # Strategy 0: Same-category candidates from document & context (dates, years, numbers, people, places, orgs)
        combined_text = "\n".join(p for p in [document_text or "", context or ""] if p.strip())
        if target_category in ("YEAR", "DATE", "NUMERIC", "PERSON", "LOCATION", "ORG"):
            same_cat_cands = self.get_same_category_document_candidates(
                document_text=combined_text,
                target_answer=correct_answer,
                target_category=target_category,
            )
            for c in same_cat_cands:
                raw_candidates.append((c, "same_category"))

        # Strategy 1 & 2: WordNet Co-hyponyms & Relations (most effective for concept/noun answers)
        if target_category not in ("YEAR", "DATE", "NUMERIC", "PERSON"):
            wn_candidates = self.get_wordnet_cohyponyms(correct_answer)
            for c in wn_candidates:
                raw_candidates.append((c, "wordnet"))

            if include_hypernyms_hyponyms:
                wn_rel_candidates = self.get_wordnet_hypernyms_and_hyponyms(correct_answer)
                for c in wn_rel_candidates:
                    raw_candidates.append((c, "wordnet_relation"))

        # Strategy 3: Broader Document Concepts (spaCy)
        if document_text and document_text.strip():
            doc_candidates = self.get_spacy_document_candidates(document_text, correct_answer)
            for c in doc_candidates:
                raw_candidates.append((c, "document_concept"))

        # Strategy 4: Phase 1 Keywords
        if phase1_keywords:
            for kw in phase1_keywords:
                if kw and isinstance(kw, str):
                    raw_candidates.append((kw.title(), "keyword"))

        # Strategy 5: Local Context-derived Concepts
        context_candidates = self.get_spacy_document_candidates(context, correct_answer)
        for c in context_candidates:
            raw_candidates.append((c, "context_entity"))

        # Filter and rank
        selected, all_evaluated = self.filter_and_rank_candidates(
            raw_candidates=raw_candidates,
            correct_answer=correct_answer,
            context=context,
            question=question,
            top_k=num_distractors,
            exclude_candidates=exclude_candidates,
            min_similarity_override=min_similarity_override,
        )

        if len(selected) >= num_distractors:
            return DistractorResult(
                correct_answer=correct_answer,
                distractors=selected[:num_distractors],
                status="success",
                message=f"Successfully generated {num_distractors} validated distractors.",
                all_candidates=[e.to_dict() for e in all_evaluated],
            )
        else:
            return DistractorResult(
                correct_answer=correct_answer,
                distractors=selected,
                status="insufficient_distractors",
                message=(
                    f"Only {len(selected)} valid distractors met the strict semantic and "
                    f"grounding criteria ({num_distractors} required). Did not fabricate random options."
                ),
                all_candidates=[e.to_dict() for e in all_evaluated],
            )

