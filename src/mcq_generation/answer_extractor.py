"""Answer Extraction & Context Grounding Module for QuizGen AI (Phase 3).

Identifies, extracts, validates, and grounds correct answers from the source context:
- Linguistic candidate extraction: spaCy noun chunks, named entities, and proper/common nouns
- Hybrid matching: matches Phase 2 intended answers against grounded contextual candidates
- Strict context validation: ensures answers are genuinely supported by source text
- Guardrail: prevents accepting answers solely because they appear in the question string
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple
import re

import spacy
from spacy.language import Language

from src.config import SPACY_MODEL, get_logger

logger = get_logger("AnswerExtractor")


@dataclass
class AnswerCandidate:
    """Represents an extracted potential answer candidate."""

    text: str
    normalized: str
    source_type: str  # "named_entity", "noun_phrase", "noun", "keyword"
    label: Optional[str] = None
    start_char: int = -1
    end_char: int = -1

    def to_dict(self) -> Dict[str, Any]:
        """Converts to dictionary representation."""
        return asdict(self)


@dataclass
class AnswerExtractionResult:
    """Structured output for the answer extraction and validation step."""

    question: str
    context: str
    answer: str
    answer_candidates: List[str]
    is_answer_valid: bool
    validation_reason: str = ""
    candidate_details: List[Dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        """Converts to dictionary matching Phase 3 schema."""
        return {
            "question": self.question,
            "context": self.context,
            "answer": self.answer,
            "answer_candidates": self.answer_candidates,
            "is_answer_valid": self.is_answer_valid,
            "validation_reason": self.validation_reason,
        }


class AnswerExtractor:
    """Extracts candidate answers and validates contextual grounding for MCQs."""

    def __init__(self, spacy_nlp: Optional[Language] = None) -> None:
        """Initializes the answer extractor with spaCy pipeline."""
        if spacy_nlp is not None:
            self.nlp = spacy_nlp
        else:
            try:
                self.nlp = spacy.load(SPACY_MODEL)
            except Exception:
                logger.warning("Spacy model '%s' not loaded directly. Loading blank en...", SPACY_MODEL)
                self.nlp = spacy.blank("en")

    @staticmethod
    def normalize_text(text: str) -> str:
        """Normalizes text for robust semantic and string comparison."""
        if not text:
            return ""
        cleaned = text.lower().strip()
        cleaned = re.sub(r"[^\w\s-]", " ", cleaned)
        return " ".join(cleaned.split())

    def extract_candidates_from_context(
        self,
        context: str,
        external_keywords: Optional[List[str]] = None,
    ) -> List[AnswerCandidate]:
        """Extracts candidate answers from context using spaCy and external keywords.

        Extracts:
        1. Named Entities (NER)
        2. Noun Chunks (multi-word noun phrases)
        3. Single Nouns & Proper Nouns (POS tagging)
        4. External keywords (from Phase 1 TF-IDF)
        """
        if not context or not context.strip():
            return []

        doc = self.nlp(context)
        candidates: List[AnswerCandidate] = []
        seen_normalized: Set[str] = set()

        # Helper to register candidates cleanly
        def add_candidate(text_val: str, source_type: str, label: Optional[str] = None, start: int = -1, end: int = -1):
            raw_text = " ".join((text_val or "").split()).strip(" '\"`.,;:!?")
            # Clean leading/trailing determiners/articles (e.g. 'the chloroplast' -> 'chloroplast')
            cleaned_text = re.sub(r"^(the|a|an)\s+", "", raw_text, flags=re.IGNORECASE).strip(" '\"`.,;:!?")
            norm = self.normalize_text(cleaned_text)

            if len(norm) >= 2 and norm not in seen_normalized:
                seen_normalized.add(norm)
                candidates.append(
                    AnswerCandidate(
                        text=cleaned_text,
                        normalized=norm,
                        source_type=source_type,
                        label=label,
                        start_char=start,
                        end_char=end,
                    )
                )

        # 1. Named Entities (Highest priority; skip overly generic single-word numeric/date if ambiguous)
        for ent in doc.ents:
            if ent.label_ not in ("DATE", "TIME", "PERCENT", "MONEY"):
                add_candidate(ent.text, "named_entity", label=ent.label_, start=ent.start_char, end=ent.end_char)

        # 2. Complete Multi-Word Noun Phrases (preferred over isolated unigrams)
        multi_word_chunks: List[Tuple[str, int, int]] = []
        single_word_chunks: List[Tuple[str, int, int]] = []
        for chunk in doc.noun_chunks:
            if all(token.pos_ == "PRON" for token in chunk) or chunk[0].pos_ == "VERB":
                continue
            chunk_clean = re.sub(r"^(the|a|an)\s+", "", " ".join(chunk.text.split()), flags=re.IGNORECASE).strip()
            if len(chunk_clean.split()) >= 2:
                multi_word_chunks.append((chunk_clean, chunk.start_char, chunk.end_char))
            else:
                single_word_chunks.append((chunk_clean, chunk.start_char, chunk.end_char))

        for chunk_text, s_char, e_char in multi_word_chunks:
            add_candidate(chunk_text, "noun_phrase", start=s_char, end=e_char)

        # 3. Multi-word external Phase 1 keywords
        single_ext_kws: List[str] = []
        if external_keywords:
            for kw in external_keywords:
                if kw and isinstance(kw, str):
                    if len(kw.split()) >= 2:
                        add_candidate(kw, "keyword")
                    else:
                        single_ext_kws.append(kw)

        # 4. Single-word noun chunks, nouns, and unigram keywords (skip if subsumed in a multi-word phrase)
        multi_word_norms = [c.normalized for c in candidates if len(c.normalized.split()) >= 2]
        for chunk_text, s_char, e_char in single_word_chunks:
            c_norm = self.normalize_text(chunk_text)
            if not any(re.search(r"\b" + re.escape(c_norm) + r"\b", mw) for mw in multi_word_norms):
                add_candidate(chunk_text, "noun_phrase", start=s_char, end=e_char)

        for token in doc:
            if token.pos_ in ("NOUN", "PROPN") and not token.is_stop and len(token.text) >= 3:
                t_norm = self.normalize_text(token.text)
                if not any(re.search(r"\b" + re.escape(t_norm) + r"\b", mw) for mw in multi_word_norms):
                    add_candidate(token.text, "noun", label=token.pos_, start=token.idx, end=token.idx + len(token.text))

        for kw in single_ext_kws:
            k_norm = self.normalize_text(kw)
            if k_norm and not any(re.search(r"\b" + re.escape(k_norm) + r"\b", mw) for mw in multi_word_norms):
                add_candidate(kw, "keyword")

        return candidates

    def is_answer_grounded_in_context(self, answer: str, context: str) -> Tuple[bool, str]:
        """Validates that the answer is genuinely grounded in the context text.

        Checks:
        1. Non-empty string
        2. Exact or normalized substring match
        3. Token subset match (e.g. 'chloroplast' inside 'chloroplasts')
        4. Not merely a generic stopword
        """
        if not answer or not answer.strip():
            return False, "Answer is empty or whitespace."
        if not context or not context.strip():
            return False, "Context is empty or whitespace."

        ans_norm = self.normalize_text(answer)
        ctx_norm = self.normalize_text(context)

        if not ans_norm:
            return False, "Answer contains no alphanumeric characters."

        # Exact normalized match
        if re.search(r"\b" + re.escape(ans_norm) + r"\b", ctx_norm):
            return True, "Exact word boundary match in context."

        # Stem / Lemmatized sub-match (e.g. singular vs plural: 'chloroplast' in 'chloroplasts')
        ans_tokens = ans_norm.split()
        ctx_tokens = set(ctx_norm.split())

        if all(token in ctx_tokens for token in ans_tokens):
            return True, "All answer tokens present in context."

        # Check for morphological sub-token matching
        matching_tokens = [
            t for t in ans_tokens
            if any(t in ct or ct in t for ct in ctx_tokens if len(t) >= 4 and len(ct) >= 4)
        ]
        if len(matching_tokens) == len(ans_tokens) and len(ans_tokens) > 0:
            return True, "Morphological variant match in context."

        return False, f"Answer '{answer}' cannot be grounded in the context passage."

    def extract_and_validate_answer(
        self,
        question: str,
        context: str,
        intended_answer: Optional[str] = None,
        phase1_keywords: Optional[List[str]] = None,
    ) -> AnswerExtractionResult:
        """Extracts candidates and establishes the verified correct answer.

        Args:
            question: Generated question text from Phase 2.
            context: Supporting context passage.
            intended_answer: Candidate answer supplied by Phase 2.
            phase1_keywords: Optional keywords extracted during Phase 1.

        Returns:
            AnswerExtractionResult with validation status and candidate list.
        """
        # Step 1: Extract candidates from context
        candidates = self.extract_candidates_from_context(
            context=context,
            external_keywords=phase1_keywords,
        )
        candidate_strings = [c.text for c in candidates]

        # Step 2: Validate intended answer if provided
        selected_answer = (intended_answer or "").strip()
        is_valid = False
        reason = ""

        if selected_answer:
            is_grounded, ground_reason = self.is_answer_grounded_in_context(
                answer=selected_answer, context=context
            )
            if is_grounded:
                # Answer is grounded in context
                # Clean determiners
                clean_ans = re.sub(r"^(the|a|an)\s+", "", selected_answer, flags=re.IGNORECASE).strip()
                selected_answer = clean_ans
                is_valid = True
                reason = ground_reason
            else:
                # Intended answer failed context grounding!
                # Try finding best matching candidate from extracted candidates
                norm_intended = self.normalize_text(selected_answer)
                best_match = None
                for c in candidates:
                    if c.normalized in norm_intended or norm_intended in c.normalized:
                        best_match = c.text
                        break

                if best_match:
                    selected_answer = best_match
                    is_valid = True
                    reason = f"Intended answer mapped to contextual candidate '{best_match}'."
                else:
                    is_valid = False
                    reason = ground_reason
        else:
            # No intended answer provided: select top ranked candidate from context
            if candidates:
                selected_answer = candidates[0].text
                is_valid = True
                reason = "Selected top contextual candidate (no intended answer provided)."
            else:
                selected_answer = ""
                is_valid = False
                reason = "No valid answer candidates could be extracted from context."

        # Guardrail: Prevent trivial tautology where question leaks the answer entirely
        if is_valid and selected_answer:
            q_norm = self.normalize_text(question)
            ans_norm = self.normalize_text(selected_answer)
            # If the question is simply "What is {answer}?", it is valid, but if question equals answer, reject
            if q_norm == ans_norm:
                is_valid = False
                reason = "Question and answer are identical."

        return AnswerExtractionResult(
            question=question.strip(),
            context=context.strip(),
            answer=selected_answer,
            answer_candidates=candidate_strings[:15],  # Top 15 candidates
            is_answer_valid=is_valid,
            validation_reason=reason,
            candidate_details=[c.to_dict() for c in candidates[:15]],
        )

