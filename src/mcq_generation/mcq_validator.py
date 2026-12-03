"""MCQ Validation Module for QuizGen AI (Phase 3).

Applies multi-stage structural, linguistic, and contextual validation to constructed MCQs:
- Structural integrity: exactly 4 unique options, question non-empty, correct answer present
- Answer grounding: verifies that correct answer is explicitly supported by source context
- Distractor plausibility & exclusion: ensures distractors are distinct, non-synonymous, and not false positives
- Question well-formedness: checks grammar, length, ending punctuation, and interrogative starter
- Returns an interpretable validation score (0.0 - 1.0) and explicit diagnostic error messages
"""

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple
import re

from nltk.corpus import wordnet as wn

from src.config import MIN_VALIDATION_SCORE, TOTAL_MCQ_OPTIONS, get_logger
from src.nlp.question_quality import (
    check_answer_question_consistency,
    is_title_or_malformed_question,
)

logger = get_logger("MCQValidator")

INTERROGATIVE_WORDS = {
    "what", "which", "who", "whom", "whose", "why", "where",
    "when", "how", "name", "identify", "describe", "explain", "state",
    "does", "do", "did", "is", "are", "was", "were", "can", "could",
}


@dataclass
class ValidationResult:
    """Stores the complete validation audit for an MCQ."""

    is_valid: bool
    errors: List[str]
    warnings: List[str]
    validation_score: float
    check_breakdown: Dict[str, bool] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Converts result to JSON-compliant dictionary."""
        return {
            "is_valid": self.is_valid,
            "errors": self.errors,
            "warnings": self.warnings,
            "validation_score": round(self.validation_score, 2),
            "check_breakdown": self.check_breakdown,
        }


class MCQValidator:
    """Validates full MCQ structures against educational, linguistic, and grounding rules."""

    def __init__(self, min_score_threshold: float = MIN_VALIDATION_SCORE) -> None:
        """Initializes the validator with score cutoff."""
        self.min_score_threshold = min_score_threshold

    @staticmethod
    def normalize(text: str) -> str:
        """Normalizes string for comparison."""
        text = text.lower().strip()
        text = re.sub(r"[^\w\s-]", "", text)
        return " ".join(text.split())

    @staticmethod
    def _simple_lemma_key(norm_text: str) -> str:
        """Lightweight singular/plural normalization for equivalence checks."""
        words = norm_text.split()
        out = []
        for w in words:
            if len(w) > 4 and w.endswith("ies"):
                out.append(w[:-3] + "y")
            elif len(w) > 4 and w.endswith("es") and not w.endswith(("ses", "xes", "zes")):
                out.append(w[:-1])
            elif len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
                out.append(w[:-1])
            else:
                out.append(w)
        return " ".join(out)

    def _get_synonyms_safe(self, term: str) -> Set[str]:
        """Retrieves WordNet synonyms safely without crashing if WordNet is missing."""
        synonyms: Set[str] = set()
        clean_term = self.normalize(term).replace(" ", "_")
        if not clean_term:
            return synonyms
        try:
            for syn in wn.synsets(clean_term):
                for lemma in syn.lemmas():
                    s_norm = self.normalize(lemma.name().replace("_", " "))
                    if s_norm:
                        synonyms.add(s_norm)
        except LookupError as e:
            logger.warning("WordNet resource unavailable during MCQ validation (%s).", e)
        return synonyms

    @staticmethod
    def _matches_acronym(term_a: str, term_b: str) -> bool:
        """Detects acronym/expansion equivalence (e.g. 'AI' vs 'Artificial Intelligence')."""
        wa = [w for w in term_a.split() if w]
        wb = [w for w in term_b.split() if w]
        if len(wa) == 1 and len(wb) >= 2 and 2 <= len(wa[0]) <= 6:
            initials = "".join(w[0] for w in wb)
            if wa[0] == initials:
                return True
        if len(wb) == 1 and len(wa) >= 2 and 2 <= len(wb[0]) <= 6:
            initials = "".join(w[0] for w in wa)
            if wb[0] == initials:
                return True
        return False

    def _are_equivalent_terms(self, term_a: str, term_b: str) -> Tuple[bool, str]:
        """Checks if two options are identical, acronyms, morphological variants, or WordNet synonyms."""
        norm_a = self.normalize(term_a)
        norm_b = self.normalize(term_b)
        if not norm_a or not norm_b:
            return False, ""
        if norm_a == norm_b:
            return True, "exact_normalized_duplicate"
        if self._matches_acronym(norm_a, norm_b):
            return True, "acronym_equivalent"
        if self._simple_lemma_key(norm_a) == self._simple_lemma_key(norm_b):
            return True, "morphological_duplicate"
        syns_a = self._get_synonyms_safe(norm_a)
        if norm_b in syns_a:
            return True, "wordnet_synonym"
        syns_b = self._get_synonyms_safe(norm_b)
        if norm_a in syns_b:
            return True, "wordnet_synonym"
        return False, ""

    def validate_mcq(
        self,
        question: str,
        options: List[str],
        correct_answer: str,
        context: str,
    ) -> ValidationResult:
        """Runs the complete suite of MCQ validation checks.

        Args:
            question: The question stem.
            options: List of choices (expected exactly 4).
            correct_answer: The designated correct choice.
            context: The source reference passage.

        Returns:
            ValidationResult with boolean is_valid, list of errors/warnings, and score.
        """
        errors: List[str] = []
        warnings: List[str] = []
        checks: Dict[str, bool] = {}

        # ---------------------------------------------------------------------
        # 1. Structural & Option Uniqueness Validation
        # ---------------------------------------------------------------------
        q_clean = (question or "").strip()
        q_norm = self.normalize(q_clean)
        q_words = q_norm.split()
        has_question = len(q_clean) >= 8 and len(q_words) >= 3
        checks["has_valid_question_text"] = has_question
        if not has_question:
            errors.append("Question stem is empty or too short (< 8 characters or < 3 words).")

        # Check 1.2: Exactly 4 non-empty options
        non_empty_options = [opt.strip() for opt in (options or []) if opt and str(opt).strip()]
        has_four_options = len(options or []) == TOTAL_MCQ_OPTIONS and len(non_empty_options) == TOTAL_MCQ_OPTIONS
        checks["has_four_options"] = has_four_options
        if not has_four_options:
            errors.append(
                f"MCQ must have exactly {TOTAL_MCQ_OPTIONS} options. Found: {len(non_empty_options)} valid of {len(options or [])}."
            )

        # Check 1.3: Unique & non-equivalent options
        option_norms = [self.normalize(opt) for opt in non_empty_options]
        unique_options = (
            len(set(option_norms)) == len(options or [])
            and len(non_empty_options) == len(options or [])
        )
        # Also detect morphological or synonym equivalence between any pair of options
        equivalent_pair_msg = None
        if unique_options and len(non_empty_options) >= 2:
            for i in range(len(non_empty_options)):
                for j in range(i + 1, len(non_empty_options)):
                    is_eq, eq_reason = self._are_equivalent_terms(non_empty_options[i], non_empty_options[j])
                    if is_eq:
                        unique_options = False
                        equivalent_pair_msg = (
                            f"Options '{non_empty_options[i]}' and '{non_empty_options[j]}' "
                            f"are equivalent ({eq_reason})."
                        )
                        break
                if equivalent_pair_msg:
                    break

        checks["options_are_unique"] = unique_options
        if not unique_options:
            errors.append(
                equivalent_pair_msg
                or "Options contain duplicates, blank entries, or case-insensitive repetitions."
            )

        # Check 1.4: Correct answer is present in options EXACTLY ONCE
        ans_clean = (correct_answer or "").strip()
        ans_norm = self.normalize(ans_clean)
        ans_occurrences = sum(1 for on in option_norms if on == ans_norm) if ans_norm else 0
        ans_in_options = bool(ans_norm) and ans_occurrences == 1
        checks["correct_answer_in_options"] = ans_in_options
        if ans_occurrences == 0:
            errors.append(f"Correct answer '{correct_answer}' is not present in the options list.")
        elif ans_occurrences > 1:
            errors.append(f"Correct answer '{correct_answer}' appears {ans_occurrences} times in options (must appear once).")

        # ---------------------------------------------------------------------
        # 2. Answer Grounding & Leakage Validation
        # ---------------------------------------------------------------------
        ctx_clean = (context or "").strip()
        ctx_norm = self.normalize(ctx_clean)

        has_context = len(ctx_clean) >= 15
        checks["has_context"] = has_context
        if not has_context:
            errors.append("Source context passage is empty or too short.")

        ans_in_context = bool(ans_norm and re.search(r"\b" + re.escape(ans_norm) + r"\b", ctx_norm))
        if not ans_in_context and ans_norm:
            ans_tokens = ans_norm.split()
            ctx_tokens = set(ctx_norm.split())
            ans_in_context = all(t in ctx_tokens for t in ans_tokens)
            if not ans_in_context:
                ans_in_context = all(
                    any(t in ct or ct in t for ct in ctx_tokens if len(t) >= 4 and len(ct) >= 4)
                    for t in ans_tokens
                )

        checks["answer_grounded_in_context"] = ans_in_context
        if not ans_in_context:
            errors.append(f"Correct answer '{correct_answer}' is not supported by the context passage.")

        # Check 2.3: Answer leakage in the question stem (strict error)
        ans_not_leaked = True
        if ans_norm and q_norm:
            if re.search(r"\b" + re.escape(ans_norm) + r"\b", q_norm):
                ans_not_leaked = False
                errors.append(f"Question stem leaks the correct answer '{correct_answer}'.")
        checks["answer_not_leaked"] = ans_not_leaked

        # ---------------------------------------------------------------------
        # 3. Distractor Equivalence & Count Validation
        # ---------------------------------------------------------------------
        distractors = [opt for opt in non_empty_options if self.normalize(opt) != ans_norm]
        has_three_distractors = len(distractors) == 3
        checks["has_three_distractors"] = has_three_distractors
        if not has_three_distractors and has_four_options and ans_in_options:
            errors.append(f"Expected 3 distinct distractors, found {len(distractors)}.")

        distractors_non_equivalent = True
        for d in distractors:
            d_norm = self.normalize(d)
            if not d_norm:
                distractors_non_equivalent = False
                errors.append("One or more distractors are empty.")
                continue
            if re.search(r"^(?:chapter|section|unit|module|part|lecture|page)\s+\d+", d.strip(), re.IGNORECASE) or "lecture notes" in d_norm:
                distractors_non_equivalent = False
                errors.append(f"Distractor '{d}' appears to be a document heading or section title.")
                continue
            if len(d_norm.split()) == 1 and re.fullmatch(r"[a-z]{4,}", d_norm):
                try:
                    if not wn.synsets(d_norm, pos=wn.NOUN) and (wn.synsets(d_norm, pos=wn.ADJ) or wn.synsets(d_norm, pos=wn.ADV)):
                        # Only flag if correct answer itself isn't also a pure adjective
                        ans_words = ans_norm.split()
                        ans_is_adj = len(ans_words) == 1 and not wn.synsets(ans_norm, pos=wn.NOUN) and bool(wn.synsets(ans_norm, pos=wn.ADJ))
                        if not ans_is_adj:
                            distractors_non_equivalent = False
                            errors.append(f"Distractor '{d}' is an isolated modifier/adjective rather than a domain concept.")
                            continue
                except LookupError:
                    pass
            is_eq, eq_reason = self._are_equivalent_terms(ans_clean, d)
            if is_eq:
                distractors_non_equivalent = False
                errors.append(
                    f"Distractor '{d}' is equivalent to correct answer '{correct_answer}' ({eq_reason})."
                )
            elif ans_norm and (d_norm in ans_norm or ans_norm in d_norm):
                distractors_non_equivalent = False
                errors.append(
                    f"Distractor '{d}' overlaps directly as a substring of '{correct_answer}'."
                )

        checks["distractors_non_equivalent"] = distractors_non_equivalent

        # ---------------------------------------------------------------------
        # 4. Question Linguistic Well-formedness & Answer-Question Consistency
        # ---------------------------------------------------------------------
        has_qmark = q_clean.endswith("?")
        checks["ends_with_question_mark"] = has_qmark
        if not has_qmark:
            warnings.append("Question does not terminate with a question mark.")

        malformed, malformed_reason = is_title_or_malformed_question(q_clean)
        checks["question_well_formed"] = not malformed
        if malformed and has_question:
            errors.append(malformed_reason)

        first_word = q_words[0] if q_words else ""
        wh_words = {"what", "which", "who", "whom", "whose", "why", "where", "when", "how"}
        # Exclude non-restrictive relative clauses (", which ...") when detecting interrogatives
        q_without_rel = re.sub(r",\s*(?:which|who|whom|whose|where)\b[^?]*", "", q_clean.lower())
        rem_words = re.findall(r"[A-Za-z0-9']+", q_without_rel)
        has_interrogative = (first_word in INTERROGATIVE_WORDS) or any(w in wh_words for w in rem_words)
        checks["has_interrogative_intent"] = has_interrogative
        if not has_interrogative:
            errors.append(
                f"Question appears to be a declarative statement or malformed ('{q_clean[:60]}')."
            )

        # Answer-question factual/clause consistency & answerability check
        if has_question and has_context and ans_clean:
            is_consistent, cons_reason = check_answer_question_consistency(q_clean, ans_clean, ctx_clean)
            checks["question_answer_consistent"] = is_consistent
            if not is_consistent:
                errors.append(cons_reason)
        else:
            checks["question_answer_consistent"] = False

        # Question lexical overlap with context
        q_tokens = set(q_words)
        ctx_tokens = set(ctx_norm.split())
        overlap = len(q_tokens.intersection(ctx_tokens))
        has_relevance = (overlap / max(len(q_tokens), 1)) >= 0.25 if q_tokens else False
        checks["question_lexical_grounding"] = has_relevance
        if not has_relevance:
            warnings.append("Question has low token overlap (< 25%) with supporting context.")

        # ---------------------------------------------------------------------
        # Score Computation & Verdict
        # ---------------------------------------------------------------------
        total_checks = len(checks)
        passed_checks = sum(1 for v in checks.values() if v)
        raw_score = passed_checks / max(total_checks, 1)

        critical_checks = [
            "has_valid_question_text",
            "has_four_options",
            "options_are_unique",
            "correct_answer_in_options",
            "has_context",
            "answer_grounded_in_context",
            "answer_not_leaked",
            "has_three_distractors",
            "distractors_non_equivalent",
            "question_well_formed",
            "has_interrogative_intent",
            "question_answer_consistent",
        ]
        has_critical_failure = any(not checks.get(chk, False) for chk in critical_checks)

        is_valid = (not has_critical_failure) and (raw_score >= self.min_score_threshold) and (len(errors) == 0)
        final_score = raw_score if is_valid else min(raw_score, 0.49)

        return ValidationResult(
            is_valid=is_valid,
            errors=errors,
            warnings=warnings,
            validation_score=round(final_score, 2),
            check_breakdown=checks,
        )

