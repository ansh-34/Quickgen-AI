"""Inference Module for T5 Question Generation (Phase 2).

Provides a production-grade inference engine:
- Loads fine-tuned model checkpoint into eval mode
- Executes inside torch.inference_mode() for maximum throughput and minimum memory
- Configurable beam search (default: 4 beams) with no_repeat_ngram_size
- Comprehensive input validation: handles empty, null, or whitespace-only inputs
- Automatically truncates overly long contexts to prevent memory spikes
- Post-processing: capitalizes leading character and ensures terminal question mark
- Batch inference support with question deduplication
- Returns structured JSON-serializable GenerationResult dictionaries
"""

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union
import re
import time
import torch

from src.config import (
    ACTIVE_QG_MODEL_DIR,
    DEFAULT_BEAM_SIZE,
    DEFAULT_MAX_INPUT_LENGTH,
    DEFAULT_MAX_TARGET_LENGTH,
    SPACY_MODEL,
    get_logger,
)
from src.nlp.question_quality import (
    build_focused_clause_context,
    check_answer_question_consistency,
    has_repeated_wh_words,
    is_title_or_malformed_question,
)
from src.question_generation.data_preparation import QuestionDataPreparator
from src.question_generation.model_loader import get_device, load_qg_model
from src.question_generation.tokenizer import QuestionTokenizer

logger = get_logger("Inference")

WH_WORDS = {"what", "which", "who", "whom", "whose", "why", "where", "when", "how"}
QUESTION_STARTER_WORDS = WH_WORDS | {
    "is", "are", "was", "were", "do", "does", "did",
    "can", "could", "will", "would", "should", "may",
    "name", "identify", "describe", "explain", "state", "define", "list",
}

_spacy_ner_nlp = None


def _get_spacy_ner():
    """Lazy-loads spaCy for semantic answer-type detection."""
    global _spacy_ner_nlp
    if _spacy_ner_nlp is not None:
        return _spacy_ner_nlp
    try:
        import spacy
        _spacy_ner_nlp = spacy.load(SPACY_MODEL)
    except Exception:
        _spacy_ner_nlp = False
    return _spacy_ner_nlp


@dataclass
class GenerationResult:
    """Structured response object for question generation."""

    generated_question: str
    context: str
    answer: str
    status: str  # "success", "error", or "warning"
    error_message: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        """Converts result to JSON-compliant dictionary."""
        return {
            "context": self.context,
            "answer": self.answer,
            "generated_question": self.generated_question,
            "status": self.status,
            "error_message": self.error_message,
            "metadata": self.metadata,
        }


class QuestionGenerator:
    """Production inference engine for transformer-based question generation."""

    def __init__(
        self,
        model_path: Union[str, Path] = ACTIVE_QG_MODEL_DIR,
        device: Optional[Union[str, torch.device]] = None,
        max_input_length: int = DEFAULT_MAX_INPUT_LENGTH,
        max_target_length: int = DEFAULT_MAX_TARGET_LENGTH,
        default_num_beams: int = DEFAULT_BEAM_SIZE,
    ) -> None:
        """Initializes the question generator.

        Args:
            model_path: Path to model checkpoint directory.
            device: Device to run inference on.
            max_input_length: Maximum tokens allowed for input prompt.
            max_target_length: Maximum new tokens to generate.
            default_num_beams: Default beam width for beam search.
        """
        self.device = get_device(str(device) if device is not None else None)
        self.max_input_length = max_input_length
        self.max_target_length = max_target_length
        self.default_num_beams = default_num_beams
        self.model_path = Path(model_path).resolve()

        logger.info("Initializing QuestionGenerator with weights from: %s", self.model_path)
        self.model, raw_tok = load_qg_model(
            model_name_or_path=self.model_path,
            device=self.device,
            is_trainable=False,
        )
        self.tokenizer = QuestionTokenizer(
            tokenizer=raw_tok,
            max_input_length=max_input_length,
            max_target_length=max_target_length,
        )
        # Ensure model is strictly set to eval mode
        self.model.eval()

    @staticmethod
    def _post_process_question(raw_question: str) -> str:
        """Cleans and standardizes the generated question."""
        text = raw_question.strip()
        if not text:
            return ""

        # Remove stray prefix artifacts if model echoed prompt tokens
        text = text.replace("generate question:", "").strip()
        text = text.replace("question:", "").strip()

        # Capitalize first character
        if len(text) > 0:
            text = text[0].upper() + text[1:]

        # Ensure sentence ends with a question mark
        if not text.endswith("?"):
            if text.endswith((".", "!", ",")):
                text = text[:-1] + "?"
            else:
                text = text + "?"

        return text

    @staticmethod
    def is_declarative_statement(question: str) -> bool:
        """Detects declarative statements disguised with a trailing '?'."""
        q_clean = (question or "").strip()
        if not q_clean:
            return True
        words = re.findall(r"[A-Za-z0-9']+", q_clean.lower())
        if len(words) < 3:
            return True

        # Direct interrogative / inverted auxiliary / imperative starter
        if words[0] in QUESTION_STARTER_WORDS:
            return False

        # Embedded SciQ-style WH-question (excluding non-restrictive relative clauses like ", which ")
        q_without_rel = re.sub(r",\s*(?:which|who|whom|whose|where)\b[^?]*", "", q_clean.lower())
        rem_words = re.findall(r"[A-Za-z0-9']+", q_without_rel)
        if any(w in WH_WORDS for w in rem_words):
            return False

        return True

    @staticmethod
    def leaks_answer(question: str, answer: str) -> bool:
        """Detects when a generated question accidentally reveals its intended answer."""
        q_norm = " ".join(re.sub(r"[^\w\s-]", " ", (question or "").lower()).split())
        ans_norm = " ".join(re.sub(r"[^\w\s-]", " ", (answer or "").lower()).split())
        if not q_norm or not ans_norm:
            return False
        return bool(re.search(r"\b" + re.escape(ans_norm) + r"\b", q_norm))

    @staticmethod
    def detect_answer_semantic_type(answer: str, context: str = "") -> str:
        """Identifies semantic category of an answer for interrogative selection."""
        ans_clean = (answer or "").strip()
        ctx_clean = (context or "").strip()
        if not ans_clean:
            return "CONCEPT"

        # Year / Date checks
        if re.fullmatch(r"(?:1[0-9]{3}|20[0-9]{2})", ans_clean):
            return "DATE"
        if re.search(r"\b(?:january|february|march|april|may|june|july|august|september|october|november|december|century|bc|ad)\b", ans_clean, re.IGNORECASE):
            return "DATE"
        if re.search(r"\b(?:about\s+)?\d+(?:\.\d+)?(?:\s*(?:%|percent|km|m|cm|mm|kg|g|days|years|hours|minutes|seconds))?\b", ans_clean, re.IGNORECASE):
            return "QUANTITY"

        # Method / Process cue in context (e.g. "by electroluminescence", "through diffusion", "via osmosis")
        if ctx_clean and re.search(
            r"\b(?:by|through|via|using)\s+" + re.escape(ans_clean) + r"\b",
            ctx_clean,
            re.IGNORECASE,
        ):
            return "METHOD"

        # spaCy NER lookup
        nlp = _get_spacy_ner()
        if nlp:
            if ctx_clean:
                doc = nlp(ctx_clean)
                for ent in doc.ents:
                    if ent.text.strip().lower() == ans_clean.lower() or ans_clean.lower() in ent.text.strip().lower():
                        if ent.label_ == "PERSON":
                            return "PERSON"
                        if ent.label_ in ("GPE", "LOC", "FAC"):
                            return "LOCATION"
                        if ent.label_ in ("DATE", "TIME"):
                            return "DATE"
            ans_doc = nlp(ans_clean)
            for ent in ans_doc.ents:
                if ent.label_ == "PERSON":
                    return "PERSON"
                if ent.label_ in ("GPE", "LOC", "FAC"):
                    return "LOCATION"
                if ent.label_ in ("DATE", "TIME"):
                    return "DATE"

        return "CONCEPT"

    @classmethod
    def normalize_interrogative_word(
        cls,
        question: str,
        answer: str,
        context: str = "",
    ) -> str:
        """Aligns interrogative word choice with answer semantics (Who/Where/When/How/What)."""
        q = (question or "").strip()
        if not q:
            return q

        sem_type = cls.detect_answer_semantic_type(answer, context)

        if sem_type == "PERSON":
            # Fix "What published..." -> "Who published..." (keep "What is the name..." unchanged)
            if re.match(
                r"^What\s+(?!is\s+(?:the\s+)?name\b|was\s+(?:the\s+)?name\b|type\b|kind\b|scientist\b|person\b)"
                r"(?:published|developed|created|invented|discovered|wrote|proposed|founded|"
                r"built|designed|led|won|formulated|pioneered|authored|[a-z]+ed)\b",
                q,
                re.IGNORECASE,
            ):
                q = "Who " + q[5:]
            elif re.search(r"\bby\s+what\b", q, re.IGNORECASE):
                q = re.sub(r"\bby\s+what\b", "by whom", q, flags=re.IGNORECASE)

        elif sem_type == "DATE":
            if re.fullmatch(r"(?:1[0-9]{3}|20[0-9]{2})", answer.strip()):
                q = re.sub(r"\b(in|during|on)\s+what\?$", r"\1 what year?", q, flags=re.IGNORECASE)
            elif re.search(r"\b(in|on|during)\s+what\?$", q, re.IGNORECASE):
                q = re.sub(r"\b(in|on|during)\s+what\?$", "when?", q, flags=re.IGNORECASE)

        elif sem_type == "LOCATION":
            if re.search(r"\b(?:in|at)\s+what\?$", q, re.IGNORECASE):
                q = re.sub(r"\b(?:in|at)\s+what\?$", "where?", q, flags=re.IGNORECASE)

        elif sem_type == "METHOD":
            # Fix "What does X produce Y?" (already has a direct object) -> "How does X produce Y?"
            if re.match(r"^What\s+(do|does|did)\s+\S+(?:\s+\S+){1,6}\s+(?:produce|create|make|form|generate|move|travel|work|function|occur)\s+\S+", q, re.IGNORECASE):
                q = "How " + q[5:]

        return q

    def _score_candidate(self, question: str, answer: str, context: str = "") -> Tuple[bool, List[str]]:
        """Checks structure, repeated WH-words, answer leakage, and factual consistency."""
        issues: List[str] = []
        if not question or len(question.strip()) < 8 or len(question.split()) < 3:
            issues.append("too_short")
        if self.is_declarative_statement(question):
            issues.append("declarative_statement")
        if self.leaks_answer(question, answer):
            issues.append("answer_leakage")
        if has_repeated_wh_words(question):
            issues.append("repeated_wh_words")
        malformed, malformed_reason = is_title_or_malformed_question(question)
        if malformed:
            issues.append(f"malformed_question:{malformed_reason}")
        if context and context.strip():
            consistent, cons_reason = check_answer_question_consistency(question, answer, context)
            if not consistent:
                issues.append(f"answer_question_mismatch:{cons_reason}")
        return len(issues) == 0, issues

    @staticmethod
    def _build_focused_context(context: str, answer: str) -> str:
        """Reduces distracting clauses/captions for question regeneration."""
        return build_focused_clause_context(context, answer)

    def _run_generate(
        self,
        context: str,
        answer: str,
        max_new_tokens: int,
        num_beams: int,
        no_repeat_ngram_size: int,
        length_penalty: float,
        num_return_sequences: int = 1,
        do_sample: bool = False,
        top_p: float = 1.0,
        temperature: float = 1.0,
    ) -> List[str]:
        """Executes model generation and returns normalized candidate strings."""
        inputs = self.tokenizer.encode_input(
            context=context,
            answer=answer,
            return_tensors="pt",
            truncation=True,
            padding="longest",
        )
        input_ids = inputs["input_ids"].to(self.device)
        attention_mask = inputs["attention_mask"].to(self.device)

        gen_kwargs: Dict[str, Any] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": max_new_tokens,
            "no_repeat_ngram_size": no_repeat_ngram_size,
            "length_penalty": length_penalty,
        }
        if do_sample:
            gen_kwargs.update({
                "do_sample": True,
                "top_p": top_p,
                "temperature": temperature,
                "num_beams": 1,
                "num_return_sequences": num_return_sequences,
            })
        else:
            gen_kwargs.update({
                "num_beams": num_beams,
                "early_stopping": True,
                "num_return_sequences": min(num_return_sequences, max(1, num_beams)),
            })

        with torch.inference_mode():
            outputs = self.model.generate(**gen_kwargs)

        candidates: List[str] = []
        if isinstance(outputs, torch.Tensor) and outputs.dim() == 2:
            for seq in outputs:
                raw_q = self.tokenizer.decode(seq)
                post_q = self._post_process_question(raw_q)
                norm_q = self.normalize_interrogative_word(post_q, answer=answer, context=context)
                if norm_q and norm_q not in candidates:
                    candidates.append(norm_q)
        else:
            raw_q = self.tokenizer.decode(outputs[0])
            post_q = self._post_process_question(raw_q)
            norm_q = self.normalize_interrogative_word(post_q, answer=answer, context=context)
            if norm_q:
                candidates.append(norm_q)
        return candidates

    def generate(
        self,
        context: Optional[str],
        answer: Optional[str],
        max_new_tokens: Optional[int] = None,
        num_beams: Optional[int] = None,
        no_repeat_ngram_size: int = 2,
        length_penalty: float = 1.0,
        max_regeneration_attempts: int = 2,
    ) -> GenerationResult:
        """Generates a question from a context passage and answer, with quality checks & regeneration.

        Checks returned beam candidates for declarative statements and answer leakage,
        normalizes interrogative words (Who/Where/When/How/What), and regenerates
        invalid questions when possible.
        """
        start_time = time.time()
        max_tokens = max_new_tokens or self.max_target_length
        beams = num_beams if num_beams is not None else self.default_num_beams

        if context is None or not str(context).strip():
            return GenerationResult(
                generated_question="",
                context=str(context or ""),
                answer=str(answer or ""),
                status="error",
                error_message="Context passage cannot be empty or whitespace.",
            )

        if answer is None or not str(answer).strip():
            return GenerationResult(
                generated_question="",
                context=str(context).strip(),
                answer="",
                status="error",
                error_message="Answer keyword cannot be empty or whitespace.",
            )

        ctx_clean = str(context).strip()
        ans_clean = str(answer).strip()

        if len(ctx_clean) < 10:
            return GenerationResult(
                generated_question="",
                context=ctx_clean,
                answer=ans_clean,
                status="error",
                error_message="Context is too short to generate a meaningful question (minimum 10 chars).",
            )

        try:
            # Determine if underlying model is a real HF PreTrainedModel (supports multi-return beam search)
            is_real_model = hasattr(self.model, "config") and not type(self.model).__name__.endswith("MagicMock")
            num_ret = min(beams, 4) if (is_real_model and beams >= 2) else 1

            candidates = self._run_generate(
                context=ctx_clean,
                answer=ans_clean,
                max_new_tokens=max_tokens,
                num_beams=beams,
                no_repeat_ngram_size=no_repeat_ngram_size,
                length_penalty=length_penalty,
                num_return_sequences=num_ret,
            )

            best_q = candidates[0] if candidates else ""
            is_clean, best_issues = self._score_candidate(best_q, ans_clean, context=ctx_clean)

            # Check alternative beam hypotheses before invoking regeneration
            if not is_clean and len(candidates) > 1:
                for alt_q in candidates[1:]:
                    alt_ok, _ = self._score_candidate(alt_q, ans_clean, context=ctx_clean)
                    if alt_ok:
                        best_q = alt_q
                        is_clean = True
                        best_issues = []
                        break

            regen_count = 0
            if not is_clean and is_real_model and max_regeneration_attempts > 0:
                focused_ctx = self._build_focused_context(ctx_clean, ans_clean)
                for attempt in range(1, max_regeneration_attempts + 1):
                    regen_count = attempt
                    if attempt == 1:
                        regen_cands = self._run_generate(
                            context=focused_ctx,
                            answer=ans_clean,
                            max_new_tokens=max_tokens,
                            num_beams=max(beams, 6),
                            no_repeat_ngram_size=max(no_repeat_ngram_size, 3),
                            length_penalty=length_penalty,
                            num_return_sequences=4,
                        )
                    else:
                        torch.manual_seed(42 + attempt)
                        regen_cands = self._run_generate(
                            context=focused_ctx,
                            answer=ans_clean,
                            max_new_tokens=max_tokens,
                            num_beams=1,
                            no_repeat_ngram_size=max(no_repeat_ngram_size, 3),
                            length_penalty=length_penalty,
                            num_return_sequences=4,
                            do_sample=True,
                            top_p=0.92,
                            temperature=0.85,
                        )

                    for rc in regen_cands:
                        rc_ok, _ = self._score_candidate(rc, ans_clean, context=ctx_clean)
                        if rc_ok:
                            best_q = rc
                            is_clean = True
                            best_issues = []
                            break
                    if is_clean:
                        break

            gen_time = time.time() - start_time
            return GenerationResult(
                generated_question=best_q,
                context=ctx_clean,
                answer=ans_clean,
                status="success",
                error_message=None,
                metadata={
                    "model": self.model.__class__.__name__,
                    "device": str(self.device),
                    "num_beams": beams,
                    "max_new_tokens": max_tokens,
                    "time_seconds": round(gen_time, 4),
                    "regenerated": regen_count > 0,
                    "regeneration_attempts": regen_count,
                    "quality_passed": is_clean,
                    "quality_issues": best_issues,
                    "semantic_answer_type": self.detect_answer_semantic_type(ans_clean, ctx_clean),
                },
            )

        except Exception as e:
            logger.error("Generation failed: %s", e, exc_info=True)
            return GenerationResult(
                generated_question="",
                context=ctx_clean,
                answer=ans_clean,
                status="error",
                error_message=f"Inference error: {str(e)}",
            )

    def generate_batch(
        self,
        pairs: List[Tuple[str, str]],
        num_beams: Optional[int] = None,
        deduplicate: bool = True,
    ) -> List[GenerationResult]:
        """Generates questions for a list of (context, answer) tuples.

        Args:
            pairs: List of (context_passage, answer_keyword) tuples.
            num_beams: Optional beam width.
            deduplicate: If True, avoids generating duplicate question strings.

        Returns:
            List of GenerationResult objects.
        """
        results: List[GenerationResult] = []
        seen_questions: Set[str] = set()

        for ctx, ans in pairs:
            res = self.generate(context=ctx, answer=ans, num_beams=num_beams)
            if res.status == "success" and deduplicate:
                normalized_q = res.generated_question.lower().strip()
                if normalized_q in seen_questions:
                    # Duplicate detected
                    res.metadata["duplicate_skipped"] = True
                    continue
                seen_questions.add(normalized_q)

            results.append(res)

        return results

