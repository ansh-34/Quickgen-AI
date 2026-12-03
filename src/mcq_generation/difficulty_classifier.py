"""Difficulty Classification Module for QuizGen AI (Phase 3).

Classifies constructed MCQs into three pedagogical difficulty tiers:
- Easy: Direct factual / definitional questions with high lexical overlap and simple syntax
- Medium: Functional, relational, or multi-word conceptual questions requiring basic inference
- Hard: Complex multi-clause, causal, or low-overlap questions with advanced technical terminology

Uses an interpretable, rule-based scoring rubric based on:
1. Question linguistic structure (interrogative type, clause count, question length)
2. Lexical & semantic overlap between question and context
3. Answer complexity (token length, syllable count, technical depth)
4. Context sentence cognitive load (word length, dependency depth)
"""

from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Set, Tuple
import re

from src.config import VALID_DIFFICULTY_LEVELS, get_logger

logger = get_logger("DifficultyClassifier")

EASY_PATTERNS = [
    r"\bwhat (is|are|was|were|organelle|part|element|gas|structure|type|term|form)\b",
    r"\bwhich (of the following|one|organelle|element|planet|gas|organ|structure|part)\b",
    r"\bname the\b",
    r"\bwhere is\b",
    r"\bwhen did\b",
    r"\bwho (is|was|discovered)\b",
    r"\bwhat term\b",
]

MEDIUM_PATTERNS = [
    r"\bhow (does|do|can|is)\b",
    r"\bwhy (is|do|does)\b",
    r"\bwhat is the function of\b",
    r"\bwhat role does\b",
    r"\bwhich process\b",
    r"\bwhat happens when\b",
]

HARD_PATTERNS = [
    r"\bunder what conditions\b",
    r"\bwhat is the mechanism\b",
    r"\bhow do .* differ\b",
    r"\bwhat is the primary difference\b",
    r"\bexplain why\b",
    r"\bwhat consequence\b",
]


@dataclass
class DifficultyResult:
    """Stores the difficulty classification and supporting feature breakdown."""

    difficulty: str  # "Easy", "Medium", "Hard"
    confidence: float
    features: Dict[str, Any]
    explanation: str

    def to_dict(self) -> Dict[str, Any]:
        """Converts result to JSON-serializable dictionary."""
        return {
            "difficulty": self.difficulty,
            "confidence": round(self.confidence, 2),
            "features": self.features,
            "explanation": self.explanation,
        }


class DifficultyClassifier:
    """Rule-based pedagogical difficulty classifier for educational MCQs."""

    def __init__(self) -> None:
        """Initializes the difficulty classifier."""
        pass

    @staticmethod
    def _normalize_tokens(text: str) -> List[str]:
        """Normalizes text into clean word tokens."""
        return re.findall(r"\b[A-Za-z0-9_-]+\b", text.lower())

    def compute_features(
        self,
        question: str,
        context: str,
        answer: str,
    ) -> Dict[str, Any]:
        """Extracts quantifiable linguistic and lexical features."""
        q_tokens = self._normalize_tokens(question)
        ctx_tokens = self._normalize_tokens(context)
        ans_tokens = self._normalize_tokens(answer)

        # 1. Length features
        q_len = len(q_tokens)
        ans_len = len(ans_tokens)
        ctx_len = len(ctx_tokens)

        # 2. Overlap feature
        q_set = set(q_tokens)
        ctx_set = set(ctx_tokens)
        overlap = len(q_set.intersection(ctx_set))
        overlap_pct = (overlap / max(len(q_set), 1)) * 100.0

        # 3. Linguistic pattern match
        q_lower = question.lower()
        is_easy_pattern = any(re.search(pat, q_lower) for pat in EASY_PATTERNS)
        is_medium_pattern = any(re.search(pat, q_lower) for pat in MEDIUM_PATTERNS)
        is_hard_pattern = any(re.search(pat, q_lower) for pat in HARD_PATTERNS)

        # 4. Multi-clause indicators (presence of semicolons, subordinate conjunctions: although, because, whereas)
        multi_clause = bool(re.search(r"[,;]\s*(because|although|whereas|since|while|if)\b", q_lower))

        # 5. Technical word complexity (words >= 9 characters)
        complex_words = [w for w in q_tokens if len(w) >= 9]
        technical_density = len(complex_words) / max(q_len, 1)

        return {
            "question_length_words": q_len,
            "answer_length_words": ans_len,
            "context_length_words": ctx_len,
            "context_overlap_pct": round(overlap_pct, 2),
            "is_easy_pattern": is_easy_pattern,
            "is_medium_pattern": is_medium_pattern,
            "is_hard_pattern": is_hard_pattern,
            "is_multi_clause": multi_clause,
            "technical_density": round(technical_density, 3),
        }

    def classify(
        self,
        question: str,
        context: str,
        answer: str,
    ) -> DifficultyResult:
        """Classifies the difficulty of an MCQ into Easy, Medium, or Hard.

        Args:
            question: Question stem.
            context: Supporting context sentence/passage.
            answer: Correct answer string.

        Returns:
            DifficultyResult containing assigned tier, confidence, and feature audit.
        """
        feats = self.compute_features(question, context, answer)

        # Multi-factor score accumulation
        # Higher score -> Harder question
        hardness_score = 0.0
        reasons: List[str] = []

        # Factor 1: Question Length & Clauses
        if feats["question_length_words"] > 22 or feats["is_multi_clause"]:
            hardness_score += 1.5
            reasons.append("Long multi-clause sentence structure")
        elif feats["question_length_words"] > 14:
            hardness_score += 0.8
        else:
            hardness_score -= 0.5
            reasons.append("Concise sentence length")

        # Factor 2: Lexical Context Overlap
        if feats["context_overlap_pct"] < 35.0:
            hardness_score += 1.5
            reasons.append("Low direct lexical overlap with context (requires inference)")
        elif feats["context_overlap_pct"] > 65.0:
            hardness_score -= 1.0
            reasons.append("High direct lexical overlap with context")

        # Factor 3: Question Phrasing Pattern
        if feats["is_hard_pattern"]:
            hardness_score += 1.8
            reasons.append("Mechanism or comparative reasoning inquiry")
        elif feats["is_medium_pattern"]:
            hardness_score += 0.8
            reasons.append("Functional or relational inquiry")
        elif feats["is_easy_pattern"]:
            hardness_score -= 1.0
            reasons.append("Direct factual or definitional inquiry")

        # Factor 4: Answer Complexity
        if feats["answer_length_words"] >= 3:
            hardness_score += 1.0
            reasons.append("Multi-word conceptual answer")
        elif feats["answer_length_words"] == 1 and feats["technical_density"] < 0.15:
            hardness_score -= 0.5

        # Factor 5: Technical Term Density
        if feats["technical_density"] >= 0.25:
            hardness_score += 1.0
            reasons.append("High technical vocabulary density")

        # Decision Boundaries
        if hardness_score <= -0.5:
            difficulty = "Easy"
            confidence = min(0.95, 0.70 + abs(hardness_score) * 0.1)
            explanation = "Direct factual or definition-based question with high lexical overlap."
        elif hardness_score >= 2.0:
            difficulty = "Hard"
            confidence = min(0.95, 0.70 + (hardness_score - 2.0) * 0.1)
            explanation = "Complex or multi-clause question requiring deeper comprehension and inference."
        else:
            difficulty = "Medium"
            confidence = 0.80
            explanation = "Conceptual or functional question requiring standard domain comprehension."

        if reasons:
            explanation = f"{explanation} ({'; '.join(reasons[:2])})"

        return DifficultyResult(
            difficulty=difficulty,
            confidence=round(confidence, 2),
            features=feats,
            explanation=explanation,
        )

