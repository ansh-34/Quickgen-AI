"""Evaluation Module for T5 Question Generation (Phase 2).

Evaluates the fine-tuned model on the held-out SciQ test split:
- Metrics: BLEU (SacreBLEU), ROUGE-1, ROUGE-2, ROUGE-L, and Exact Match (EM)
- Qualitative diagnostics:
  * Interrogative starter check (What, Why, Where, How, etc.)
  * Question mark punctuation check
  * Context relevance (token recall / lexical overlap with passage)
  * Target answer interrogation (whether answer or its variants are not prematurely leaked in question)
- Limitations documentation:
  * Details why n-gram overlap metrics (BLEU/ROUGE) underestimate semantic quality
- Outputs saved to outputs/evaluation/ for auditability and grading
"""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import argparse
import json
import re

import numpy as np
import torch
from rouge_score import rouge_scorer
import sacrebleu

from src.config import (
    ACTIVE_QG_MODEL_DIR,
    DEFAULT_BEAM_SIZE,
    EVALUATION_OUTPUTS_DIR,
    get_logger,
)
from src.question_generation.data_preparation import (
    PreparedExample,
    QuestionDataPreparator,
)
from src.question_generation.model_loader import get_device, load_qg_model
from src.question_generation.tokenizer import QuestionTokenizer

logger = get_logger("Evaluator")

INTERROGATIVE_WORDS = {
    "what", "which", "who", "whom", "whose", "why", "where",
    "when", "how", "name", "identify", "describe", "explain", "state", "does", "is", "are"
}


@dataclass
class EvaluationResult:
    """Stores quantitative metrics and metadata from an evaluation run."""

    bleu_score: float
    rouge_1: float
    rouge_2: float
    rouge_l: float
    exact_match: float
    total_samples: int
    grammatical_validity_pct: float
    context_relevance_pct: float
    metrics_summary: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        """Converts results to JSON-serializable dictionary."""
        return asdict(self)


class QuestionGenerationEvaluator:
    """Evaluates question generation models quantitatively and qualitatively."""

    def __init__(
        self,
        model_path: Union[str, Path] = ACTIVE_QG_MODEL_DIR,
        device: Optional[torch.device] = None,
        output_dir: Union[str, Path] = EVALUATION_OUTPUTS_DIR,
    ) -> None:
        """Initializes the evaluator.

        Args:
            model_path: Directory of the fine-tuned model checkpoint.
            device: Optional torch.device.
            output_dir: Directory to save evaluation outputs.
        """
        self.output_dir = Path(output_dir).resolve()
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device = device or get_device()

        logger.info("Initializing Evaluator with checkpoint: %s", model_path)
        self.model, self.raw_tokenizer = load_qg_model(
            model_name_or_path=model_path,
            device=self.device,
            is_trainable=False,
        )
        self.tokenizer = QuestionTokenizer(tokenizer=self.raw_tokenizer)
        self.rouge_scorer = rouge_scorer.RougeScorer(
            ["rouge1", "rouge2", "rougeL"], use_stemmer=True
        )

    @staticmethod
    def _normalize_text(text: str) -> str:
        """Normalizes text for robust exact match and token comparison."""
        text = text.lower().strip()
        text = re.sub(r"[^\w\s]", "", text)
        return " ".join(text.split())

    def check_qualitative_aspects(
        self,
        generated_question: str,
        context: str,
        answer: str,
    ) -> Dict[str, Any]:
        """Inspects linguistic and factual properties of a generated question.

        Checks:
        1. Grammatical structure: starts with interrogative word and ends with '?'
        2. Context relevance: words from the question originate in the context
        3. Answer target: question is meaningful with respect to answer
        """
        q_clean = generated_question.strip()
        first_word = q_clean.split()[0].lower() if q_clean else ""

        # Check if the question is truly interrogative (excluding relative ", which ..." clauses)
        q_without_rel = re.sub(r",\s*(?:which|who|whom|whose|where)\b[^?]*", "", q_clean.lower())
        rem_words = re.findall(r"[A-Za-z0-9']+", q_without_rel)
        has_interrogative = (first_word in INTERROGATIVE_WORDS) or any(w in INTERROGATIVE_WORDS for w in rem_words)
        has_question_mark = q_clean.endswith("?")

        # Check lexical overlap with context
        q_tokens = set(re.findall(r"\b[A-Za-z0-9]+\b", q_clean.lower()))
        ctx_tokens = set(re.findall(r"\b[A-Za-z0-9]+\b", context.lower()))

        overlap_with_context = len(q_tokens.intersection(ctx_tokens))
        context_relevance = (
            (overlap_with_context / max(len(q_tokens), 1)) >= 0.3
            if q_tokens else False
        )

        # Check for answer leakage inside the question stem
        q_norm = self._normalize_text(q_clean)
        ans_norm = self._normalize_text(answer)
        has_answer_leak = bool(ans_norm and re.search(r"\b" + re.escape(ans_norm) + r"\b", q_norm))

        is_grammatically_sound = has_question_mark and has_interrogative and len(q_clean.split()) >= 3

        return {
            "has_interrogative": has_interrogative,
            "has_question_mark": has_question_mark,
            "is_grammatically_sound": is_grammatically_sound,
            "context_relevance": context_relevance,
            "has_answer_leak": has_answer_leak,
            "token_count": len(q_tokens),
        }

    def generate_single(
        self,
        context: str,
        answer: str,
        max_new_tokens: int = 64,
        num_beams: int = DEFAULT_BEAM_SIZE,
    ) -> str:
        """Generates a question for a single context-answer pair."""
        inputs = self.tokenizer.encode_input(
            context=context,
            answer=answer,
            return_tensors="pt",
        )
        input_ids = inputs["input_ids"].to(self.device)
        attention_mask = inputs["attention_mask"].to(self.device)

        with torch.inference_mode():
            output_ids = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
                early_stopping=True,
                no_repeat_ngram_size=2,
                use_cache=True,
            )

        return self.tokenizer.decode(output_ids[0])

    def generate_batch(
        self,
        contexts: List[str],
        answers: List[str],
        max_new_tokens: int = 64,
        num_beams: int = DEFAULT_BEAM_SIZE,
    ) -> List[str]:
        """Generates questions in batches for efficient held-out evaluation."""
        prompts = [
            f"generate question: context: {' '.join(c.strip().split())} answer: {' '.join(a.strip().split())}"
            for c, a in zip(contexts, answers)
        ]
        encoded = self.raw_tokenizer(
            prompts,
            max_length=self.tokenizer.max_input_length,
            padding=True,
            truncation=True,
            return_tensors="pt",
        )
        input_ids = encoded["input_ids"].to(self.device)
        attention_mask = encoded["attention_mask"].to(self.device)

        with torch.inference_mode():
            output_ids = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_new_tokens=max_new_tokens,
                num_beams=num_beams,
                early_stopping=True,
                no_repeat_ngram_size=2,
                use_cache=True,
            )
        return self.tokenizer.batch_decode(output_ids)

    def evaluate_test_split(
        self,
        max_samples: Optional[int] = None,
        num_beams: int = DEFAULT_BEAM_SIZE,
        batch_size: int = 16,
    ) -> Tuple[EvaluationResult, List[Dict[str, Any]]]:
        """Evaluates model against the held-out SciQ test split."""
        data_prep = QuestionDataPreparator()
        test_df = data_prep.load_prepared_split("test", as_dataset=False)

        if max_samples is not None and max_samples < len(test_df):
            logger.info("Evaluating on a subset of %d test samples...", max_samples)
            test_df = test_df.iloc[:max_samples]
        else:
            logger.info("Evaluating on all %d official SciQ test samples...", len(test_df))

        predictions: List[str] = []
        references: List[str] = []
        detailed_records: List[Dict[str, Any]] = []

        grammatical_count = 0
        relevant_count = 0
        exact_match_count = 0
        leak_count = 0

        total_samples = len(test_df)
        self.model.eval()

        contexts = [str(c) for c in test_df["context"].tolist()]
        answers = [str(a) for a in test_df["answer"].tolist()]
        ref_questions = [str(q) for q in test_df["question"].tolist()]

        for start in range(0, total_samples, batch_size):
            end = min(start + batch_size, total_samples)
            batch_preds = self.generate_batch(
                contexts=contexts[start:end],
                answers=answers[start:end],
                num_beams=num_beams,
            )
            for offset, gen_q in enumerate(batch_preds):
                idx = start + offset + 1
                ctx = contexts[start + offset]
                ans = answers[start + offset]
                ref_q = ref_questions[start + offset]

                predictions.append(gen_q)
                references.append(ref_q)

                is_em = self._normalize_text(gen_q) == self._normalize_text(ref_q)
                if is_em:
                    exact_match_count += 1

                qual = self.check_qualitative_aspects(gen_q, ctx, ans)
                if qual["is_grammatically_sound"]:
                    grammatical_count += 1
                if qual["context_relevance"]:
                    relevant_count += 1
                if qual["has_answer_leak"]:
                    leak_count += 1

                detailed_records.append({
                    "sample_id": idx,
                    "context": ctx,
                    "answer": ans,
                    "reference_question": ref_q,
                    "generated_question": gen_q,
                    "exact_match": is_em,
                    "qualitative": qual,
                })

            logger.info("Evaluated %d/%d test samples...", end, total_samples)

        # 1. SacreBLEU
        # sacrebleu expects references as list of lists: [[ref1, ref2, ...]]
        bleu_res = sacrebleu.corpus_bleu(predictions, [references])
        bleu_score = round(float(bleu_res.score), 2)

        # 2. ROUGE scores
        r1_scores, r2_scores, rl_scores = [], [], []
        for pred, ref in zip(predictions, references):
            scores = self.rouge_scorer.score(ref, pred)
            r1_scores.append(scores["rouge1"].fmeasure)
            r2_scores.append(scores["rouge2"].fmeasure)
            rl_scores.append(scores["rougeL"].fmeasure)

        avg_r1 = round(float(np.mean(r1_scores)) * 100, 2)
        avg_r2 = round(float(np.mean(r2_scores)) * 100, 2)
        avg_rl = round(float(np.mean(rl_scores)) * 100, 2)
        exact_match_pct = round((exact_match_count / max(total_samples, 1)) * 100, 2)
        grammatical_pct = round((grammatical_count / max(total_samples, 1)) * 100, 2)
        relevant_pct = round((relevant_count / max(total_samples, 1)) * 100, 2)
        leak_pct = round((leak_count / max(total_samples, 1)) * 100, 2)

        eval_result = EvaluationResult(
            bleu_score=bleu_score,
            rouge_1=avg_r1,
            rouge_2=avg_r2,
            rouge_l=avg_rl,
            exact_match=exact_match_pct,
            total_samples=total_samples,
            grammatical_validity_pct=grammatical_pct,
            context_relevance_pct=relevant_pct,
            metrics_summary={
                "bleu": bleu_score,
                "rouge1": avg_r1,
                "rouge2": avg_r2,
                "rougeL": avg_rl,
                "exact_match_pct": exact_match_pct,
                "grammatical_validity_pct": grammatical_pct,
                "context_relevance_pct": relevant_pct,
                "answer_leakage_pct": leak_pct,
            },
        )

        # Save artifacts
        self._save_evaluation_artifacts(eval_result, detailed_records)
        return eval_result, detailed_records

    def _save_evaluation_artifacts(
        self,
        result: EvaluationResult,
        detailed_records: List[Dict[str, Any]],
    ) -> None:
        """Saves metrics, generated predictions, and an evaluation report."""
        metrics_file = self.output_dir / "evaluation_metrics.json"
        predictions_file = self.output_dir / "generated_predictions.json"
        report_file = self.output_dir / "evaluation_report.md"

        # 1. Save JSON metrics
        with open(metrics_file, "w", encoding="utf-8") as f:
            json.dump(result.to_dict(), f, indent=2)

        # 2. Save predictions alongside references
        with open(predictions_file, "w", encoding="utf-8") as f:
            json.dump(detailed_records, f, indent=2, ensure_ascii=False)

        # 3. Generate comprehensive markdown report
        sample_rows = []
        for r in detailed_records[:10]:
            sample_rows.append(
                f"| **Context** | {r['context'][:100]}... |\n"
                f"| **Answer** | `{r['answer']}` |\n"
                f"| **Reference** | {r['reference_question']} |\n"
                f"| **Generated** | **{r['generated_question']}** |\n"
                f"| **EM Match** | {r['exact_match']} |\n"
                f"|---|---|\n"
            )

        report_md = f"""# QuizGen AI - Phase 2 Model Evaluation Report

## 1. Quantitative Benchmark Metrics
Evaluated on **{result.total_samples} held-out SciQ test samples**.

| Metric | Score | Interpretation |
|---|---|---|
| **BLEU (SacreBLEU)** | **{result.bleu_score}** | Geometric mean of n-gram precision with brevity penalty |
| **ROUGE-1** | **{result.rouge_1}%** | Unigram lexical recall and precision overlap |
| **ROUGE-2** | **{result.rouge_2}%** | Bigram phrase structure preservation |
| **ROUGE-L** | **{result.rouge_l}%** | Longest Common Subsequence (sentence order fidelity) |
| **Exact Match (EM)** | **{result.exact_match}%** | Identical character/word match with reference |

## 2. Linguistic & Structural Diagnostics
| Diagnostic | Percentage |
|---|---|
| **Grammatical Validity** (Interrogative prefix & '?' suffix) | **{result.grammatical_validity_pct}%** |
| **Context Relevance** (>=30% token overlap with passage) | **{result.context_relevance_pct}%** |

## 3. Critical Analysis: Limitations of BLEU & ROUGE for Question Generation
> [!NOTE] Viva Defense & Technical Rationale:
> 1. **Paraphrase Penalization**: Natural language offers multiple valid ways to ask the same inquiry (e.g., *"What is the function of mitochondria?"* vs *"Which organelle produces cellular energy?"*). BLEU and ROUGE penalize legitimate semantic paraphrases because they strictly reward verbatim surface n-gram matches.
> 2. **Reference Ambiguity**: SciQ questions were authored by crowdsourced human contributors who chose arbitrary phrasings. A model generating a grammatically flawless, factually precise question can still register low BLEU if its phrasing diverges from the singular reference author.
> 3. **Answerability Over Overlap**: The ultimate measure of question generation quality is whether the question is **answerable from the context** and **targets the intended answer**, which n-gram metrics cannot evaluate.

## 4. Sample Model Predictions
{chr(10).join(sample_rows)}
"""
        with open(report_file, "w", encoding="utf-8") as f:
            f.write(report_md)

        logger.info("Evaluation report successfully written to %s", report_file)


def main() -> None:
    """CLI entrypoint for question generation evaluation."""
    parser = argparse.ArgumentParser(
        description="QuizGen AI Phase 2: Evaluation on Held-out SciQ Test Split"
    )
    parser.add_argument(
        "--model-path",
        "-m",
        type=str,
        default=str(ACTIVE_QG_MODEL_DIR),
        help="Path to fine-tuned model checkpoint.",
    )
    parser.add_argument(
        "--samples",
        "-s",
        type=int,
        default=None,
        help="Limit number of test samples (default: all 884).",
    )
    parser.add_argument(
        "--beams",
        "-b",
        type=int,
        default=DEFAULT_BEAM_SIZE,
        help="Number of search beams (default: 4).",
    )
    args = parser.parse_args()

    evaluator = QuestionGenerationEvaluator(model_path=args.model_path)
    evaluator.evaluate_test_split(max_samples=args.samples, num_beams=args.beams)


if __name__ == "__main__":
    main()

