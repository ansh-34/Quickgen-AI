"""MCQ Builder & Orchestration Module for QuizGen AI (Phase 3).

Coordinates the complete Phase 3 MCQ construction pipeline:
1. Answer extraction and grounding via AnswerExtractor
2. Plausible foil generation via DistractorGenerator
3. Option assembly, deduplication, and random shuffling
4. Rule-based difficulty classification via DifficultyClassifier
5. Contextual pedagogical explanation synthesis
6. End-to-end structural and semantic validation via MCQValidator
7. Seamless end-to-end execution from Phase 2 QG output or raw documents
"""

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import json
import random
import re

from src.config import MCQS_OUTPUT_DIR, TOTAL_MCQ_OPTIONS, get_logger
from src.mcq_generation.answer_extractor import AnswerExtractionResult, AnswerExtractor
from src.mcq_generation.difficulty_classifier import DifficultyClassifier, DifficultyResult
from src.mcq_generation.distractor_generator import DistractorGenerator, DistractorResult
from src.mcq_generation.mcq_validator import MCQValidator, ValidationResult

logger = get_logger("MCQBuilder")


@dataclass
class CompleteMCQ:
    """Represents a fully constructed, validated multiple-choice question."""

    question: str
    options: List[str]
    correct_answer: str
    difficulty: str  # "Easy", "Medium", "Hard"
    explanation: str
    status: str  # "validated" or "rejected"
    source_context: str
    validation_score: float = 0.0
    correct_option_index: int = 0
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Converts to dictionary matching Phase 3 target schema."""
        return {
            "question": self.question,
            "options": self.options,
            "correct_answer": self.correct_answer,
            "difficulty": self.difficulty,
            "explanation": self.explanation,
            "status": self.status,
            "source_context": self.source_context,
            "validation_score": round(self.validation_score, 2),
            "correct_option_index": self.correct_option_index,
            "errors": self.errors,
            "warnings": self.warnings,
            "metadata": self.metadata,
        }

    def to_minimal_dict(self) -> Dict[str, Any]:
        """Returns the concise schema requested in Phase 3 prompt."""
        return {
            "question": self.question,
            "options": self.options,
            "correct_answer": self.correct_answer,
            "difficulty": self.difficulty,
            "explanation": self.explanation,
            "status": self.status,
        }


class MCQBuilder:
    """Master engine orchestrating the complete MCQ construction and validation pipeline."""

    def __init__(
        self,
        answer_extractor: Optional[AnswerExtractor] = None,
        distractor_generator: Optional[DistractorGenerator] = None,
        difficulty_classifier: Optional[DifficultyClassifier] = None,
        validator: Optional[MCQValidator] = None,
        seed: Optional[int] = 42,
        max_distractor_retries: int = 2,
    ) -> None:
        """Initializes all sub-modules for Phase 3."""
        if seed is not None:
            random.seed(seed)

        self.answer_extractor = answer_extractor or AnswerExtractor()
        self.distractor_generator = distractor_generator or DistractorGenerator()
        self.difficulty_classifier = difficulty_classifier or DifficultyClassifier()
        self.validator = validator or MCQValidator()
        self.max_distractor_retries = max(0, int(max_distractor_retries))
        logger.info(
            "MCQBuilder successfully initialized with all Phase 3 components (max_distractor_retries=%d).",
            self.max_distractor_retries,
        )

    @staticmethod
    def generate_explanation(
        question: str,
        context: str,
        answer: str,
        document_text: Optional[str] = None,
    ) -> str:
        """Synthesizes a coherent educational explanation grounded strictly in the source text."""
        ctx_clean = (context or "").strip()
        ans_clean = (answer or "").strip()

        def find_grounding_sentence(source_text: str) -> Optional[str]:
            if not source_text or not ans_clean:
                return None
            sentences = re.split(r"(?<=[.!?])\s+", source_text.strip())
            matches = [
                s.strip() for s in sentences
                if re.search(r"\b" + re.escape(ans_clean.lower()) + r"\b", s.lower())
            ]
            if matches:
                return matches[0]
            # Fallback to token presence if exact phrase split across punctuation
            ans_words = [w for w in re.findall(r"\b\w+\b", ans_clean.lower()) if len(w) >= 3]
            if ans_words:
                for s in sentences:
                    s_low = s.lower()
                    if all(re.search(r"\b" + re.escape(w) + r"\b", s_low) for w in ans_words):
                        return s.strip()
            return None

        core_explanation = (
            find_grounding_sentence(ctx_clean)
            or find_grounding_sentence(document_text or "")
            or ctx_clean
        )

        core_explanation = " ".join(core_explanation.split())
        if core_explanation and not core_explanation.endswith((".", "!", "?")):
            core_explanation += "."

        return f"Correct answer is '{ans_clean}'. As stated in the source text: \"{core_explanation}\""

    def construct_mcq(
        self,
        question: str,
        context: str,
        intended_answer: Optional[str] = None,
        document_text: Optional[str] = None,
        phase1_keywords: Optional[List[str]] = None,
        shuffle_options: bool = True,
        max_retries: Optional[int] = None,
    ) -> CompleteMCQ:
        """Builds a complete, validated MCQ with distractor regeneration retries.

        Args:
            question: Question stem from Phase 2.
            context: Supporting sentence or passage.
            intended_answer: Optional candidate answer.
            document_text: Optional full document text.
            phase1_keywords: Optional keywords from Phase 1.
            shuffle_options: Whether to randomize option order.
            max_retries: Optional override for maximum distractor regeneration attempts.

        Returns:
            CompleteMCQ instance with validation verdict.
        """
        effective_max_retries = (
            self.max_distractor_retries if max_retries is None else max(0, int(max_retries))
        )

        # Step 1: Answer Extraction & Context Grounding
        ans_res: AnswerExtractionResult = self.answer_extractor.extract_and_validate_answer(
            question=question,
            context=context,
            intended_answer=intended_answer,
            phase1_keywords=phase1_keywords,
        )

        if not ans_res.is_answer_valid:
            logger.warning("Answer validation failed: %s", ans_res.validation_reason)
            return CompleteMCQ(
                question=question,
                options=[],
                correct_answer=ans_res.answer,
                difficulty="Unknown",
                explanation="Could not ground answer in source text.",
                status="rejected",
                source_context=context,
                validation_score=0.0,
                errors=[f"Answer validation failed: {ans_res.validation_reason}"],
                metadata={"regeneration_attempts": 0},
            )

        # Candidate answer sequence: primary verified answer first; alternative grounded candidates
        # only explored when intended_answer was omitted (so explicit Q-A pairs never mismatch).
        candidate_answers = [ans_res.answer]
        if not (intended_answer and intended_answer.strip()):
            for alt in ans_res.answer_candidates:
                if alt.lower() != ans_res.answer.lower():
                    is_grounded, _ = self.answer_extractor.is_answer_grounded_in_context(alt, context)
                    if is_grounded:
                        candidate_answers.append(alt)

        base_min_sim = getattr(self.distractor_generator, "min_similarity", 0.20)
        excluded_distractors: List[str] = []
        attempts_made = 0
        last_dist_res: Optional[DistractorResult] = None
        last_val_res: Optional[ValidationResult] = None
        last_options: List[str] = []
        last_correct_ans = ans_res.answer
        last_diff_res: Optional[DifficultyResult] = None
        retry_reasons: List[str] = []

        total_passes = 1 + effective_max_retries
        for attempt in range(total_passes):
            attempts_made = attempt + 1
            # Choose answer for this attempt
            ans_idx = min(attempt, len(candidate_answers) - 1) if attempt > 0 and len(candidate_answers) > 1 else 0
            current_ans = candidate_answers[ans_idx]
            last_correct_ans = current_ans

            # On retries, conservatively relax lower similarity bound (while keeping synonym & stem bans strict)
            min_sim_override = (
                max(0.05, round(base_min_sim - 0.06 * attempt, 3))
                if attempt > 0
                else None
            )

            dist_res: DistractorResult = self.distractor_generator.generate_distractors(
                correct_answer=current_ans,
                context=context,
                question=question,
                document_text=document_text,
                phase1_keywords=phase1_keywords,
                num_distractors=3,
                exclude_candidates=excluded_distractors or None,
                include_hypernyms_hyponyms=True,
                min_similarity_override=min_sim_override,
            )
            last_dist_res = dist_res

            if dist_res.status != "success" or len(dist_res.distractors) < 3:
                reason_msg = dist_res.message or "Insufficient valid distractors generated."
                retry_reasons.append(f"Attempt {attempts_made}: {reason_msg}")
                logger.warning("Attempt %d/%d insufficient distractors: %s", attempts_made, total_passes, reason_msg)
                continue

            options = [current_ans] + dist_res.distractors[:3]
            if shuffle_options:
                random.shuffle(options)

            diff_res: DifficultyResult = self.difficulty_classifier.classify(
                question=question,
                context=context,
                answer=current_ans,
            )
            last_diff_res = diff_res

            val_res: ValidationResult = self.validator.validate_mcq(
                question=question,
                options=options,
                correct_answer=current_ans,
                context=context,
            )
            last_val_res = val_res
            last_options = options

            if val_res.is_valid:
                correct_idx = options.index(current_ans)
                explanation = self.generate_explanation(
                    question=question,
                    context=context,
                    answer=current_ans,
                    document_text=document_text,
                )
                return CompleteMCQ(
                    question=question,
                    options=options,
                    correct_answer=current_ans,
                    difficulty=diff_res.difficulty,
                    explanation=explanation,
                    status="validated",
                    source_context=context,
                    validation_score=val_res.validation_score,
                    correct_option_index=correct_idx,
                    errors=val_res.errors,
                    warnings=val_res.warnings,
                    metadata={
                        "difficulty_confidence": diff_res.confidence,
                        "difficulty_explanation": diff_res.explanation,
                        "answer_extraction_reason": ans_res.validation_reason,
                        "check_breakdown": val_res.check_breakdown,
                        "regeneration_attempts": attempt,
                        "retry_history": retry_reasons,
                    },
                )

            # Validation failed: collect problematic distractors to exclude in next retry
            retry_reasons.append(f"Attempt {attempts_made} validation errors: {'; '.join(val_res.errors)}")
            for d in dist_res.distractors:
                # If error specifically mentions this distractor, blacklist it before retrying
                if any(d.lower() in err.lower() for err in val_res.errors):
                    if d not in excluded_distractors:
                        excluded_distractors.append(d)

            # Stop retrying immediately if the question stem itself is broken/leaked/mismatched
            if (
                not val_res.check_breakdown.get("has_valid_question_text", True)
                or not val_res.check_breakdown.get("answer_not_leaked", True)
                or not val_res.check_breakdown.get("question_well_formed", True)
                or not val_res.check_breakdown.get("has_interrogative_intent", True)
                or not val_res.check_breakdown.get("question_answer_consistent", True)
            ):
                break

        # All attempts exhausted or unrecoverable question failure -> reject cleanly (never force-fill)
        final_errors = list(last_val_res.errors) if last_val_res else [
            (last_dist_res.message if last_dist_res else None) or "Could not generate 3 verified distractors."
        ]
        final_warnings = list(last_val_res.warnings) if last_val_res else []
        final_options = last_options if last_options else (
            [last_correct_ans] + (last_dist_res.distractors if last_dist_res else [])
        )
        correct_idx = final_options.index(last_correct_ans) if last_correct_ans in final_options else 0
        final_diff = last_diff_res.difficulty if last_diff_res else "Unknown"
        final_score = last_val_res.validation_score if last_val_res else 0.3

        return CompleteMCQ(
            question=question,
            options=final_options,
            correct_answer=last_correct_ans,
            difficulty=final_diff,
            explanation=self.generate_explanation(
                question=question,
                context=context,
                answer=last_correct_ans,
                document_text=document_text,
            ),
            status="rejected",
            source_context=context,
            validation_score=final_score,
            correct_option_index=correct_idx,
            errors=final_errors,
            warnings=final_warnings,
            metadata={
                "regeneration_attempts": max(0, attempts_made - 1),
                "retry_history": retry_reasons,
                "answer_extraction_reason": ans_res.validation_reason,
                "check_breakdown": last_val_res.check_breakdown if last_val_res else {},
            },
        )

    def process_phase2_output(
        self,
        phase2_output: Dict[str, Any],
        document_text: Optional[str] = None,
        phase1_keywords: Optional[List[str]] = None,
        save_output: bool = True,
        output_path: Optional[Union[str, Path]] = None,
    ) -> Dict[str, Any]:
        """Constructs and validates MCQs from the complete Phase 2 output dictionary.

        Automatically consumes propagated `extracted_text` and `keywords`/`noun_chunks`
        from `phase2_output` when explicit arguments are not supplied.
        """
        doc_name = phase2_output.get("document_name", "unknown_document")
        questions_list = phase2_output.get("questions", [])

        effective_doc_text = (
            document_text
            if document_text is not None
            else (phase2_output.get("extracted_text") or phase2_output.get("document_text") or "")
        )
        if not effective_doc_text and phase2_output.get("original_sentences"):
            effective_doc_text = " ".join(phase2_output["original_sentences"])

        effective_keywords: List[str] = []
        if phase1_keywords is not None:
            effective_keywords = list(phase1_keywords)
        else:
            effective_keywords = list(phase2_output.get("keywords", []) or [])
            # Merge propagated Phase 1 noun chunks for richer distractor pool while deduplicating
            seen_kw = {k.lower() for k in effective_keywords}
            for chunk in phase2_output.get("noun_chunks", []) or []:
                if chunk and chunk.lower() not in seen_kw:
                    effective_keywords.append(chunk)
                    seen_kw.add(chunk.lower())

        logger.info(
            "Constructing MCQs for '%s' (%d stems, doc_text=%d chars, keywords=%d)...",
            doc_name,
            len(questions_list),
            len(effective_doc_text),
            len(effective_keywords),
        )

        constructed_mcqs: List[Dict[str, Any]] = []
        validated_count = 0
        rejected_count = 0

        for q_item in questions_list:
            q_text = q_item.get("generated_question", "")
            ctx_text = q_item.get("context", "")
            ans_text = q_item.get("answer", "")

            mcq = self.construct_mcq(
                question=q_text,
                context=ctx_text,
                intended_answer=ans_text,
                document_text=effective_doc_text or None,
                phase1_keywords=effective_keywords or None,
            )

            if mcq.status == "validated":
                validated_count += 1
            else:
                rejected_count += 1

            constructed_mcqs.append(mcq.to_dict())

        result = {
            "document_name": doc_name,
            "total_mcqs_processed": len(constructed_mcqs),
            "total_validated": validated_count,
            "total_rejected": rejected_count,
            "validation_rate_pct": round(
                (validated_count / max(len(constructed_mcqs), 1)) * 100, 2
            ),
            "used_document_text": bool(effective_doc_text),
            "used_phase1_keywords_count": len(effective_keywords),
            "mcqs": constructed_mcqs,
        }

        if save_output:
            out_file = Path(output_path) if output_path else MCQS_OUTPUT_DIR / f"{Path(doc_name).stem}_mcqs.json"
            out_file.parent.mkdir(parents=True, exist_ok=True)
            with open(out_file, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
            logger.info("Saved %d constructed MCQs to %s", len(constructed_mcqs), out_file)

        return result

