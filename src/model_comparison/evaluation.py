"""Quantitative NLG and QuizGen linguistic QG evaluation (raw vs. post-processed)."""

from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from rouge_score import rouge_scorer
import sacrebleu

from src.config import get_logger
from src.model_comparison.dataset_loader import ComparisonDatasetLoader
from src.model_comparison.model_config import COMPARISON_OUTPUT_DIR
from src.nlp.question_quality import (
    check_answer_question_consistency,
    has_repeated_wh_words,
    is_title_or_malformed_question,
)
from src.question_generation.inference import QuestionGenerator

logger = get_logger("ComparisonEvaluator")


def _normalize_em(text: str) -> str:
    """Normalizes alphanumeric tokens and whitespace for exact match comparison."""
    cleaned = re.sub(r"[^\w\s]", "", str(text or "").lower().strip())
    return " ".join(cleaned.split())


def _word_tokens(text: str) -> set[str]:
    return set(re.findall(r"\b[A-Za-z0-9]+\b", str(text or "").lower()))


def _compute_optional_bertscore(
    predictions: Sequence[str],
    references: Sequence[str],
    lang: str = "en",
) -> Tuple[Optional[float], bool, str]:
    """Computes BERTScore F1 only when bert_score is installed; reports N/A otherwise."""
    if not predictions:
        return None, False, "No predictions to score."
    if importlib.util.find_spec("bert_score") is None:
        return None, False, "bert_score package is not installed; reported as N/A."
    try:
        from bert_score import score as bert_score_fn

        _, _, f1 = bert_score_fn(list(predictions), list(references), lang=lang, verbose=False)
        return round(float(f1.mean().item()) * 100.0, 2), True, "Computed via bert_score."
    except Exception as exc:
        logger.warning("BERTScore calculation skipped due to runtime error: %s", exc)
        return None, False, f"BERTScore unavailable at runtime: {exc}"


@dataclass(frozen=True)
class QGMetricBundle:
    """Full metric bundle for one prediction variant (raw or post-processed)."""

    variant: str
    total_samples: int
    bleu_score: float
    rouge_1: float
    rouge_2: float
    rouge_l: float
    exact_match_pct: float
    bert_score_f1: Optional[float]
    bert_score_available: bool
    bert_score_note: str
    interrogative_pct: float
    question_mark_pct: float
    grammatical_validity_pct: float
    answer_leakage_pct: float
    context_relevance_pct: float
    mean_context_copy_pct: float
    high_context_copy_pct: float
    quizgen_quality_pass_pct: float
    failure_reason_counts: Dict[str, int]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def diagnose_prediction_quality(
    question: str,
    context: str,
    answer: str,
) -> Dict[str, Any]:
    """Runs QuizGen linguistic, answer-leakage, grounding, and consistency checks on one prediction."""
    q_clean = str(question or "").strip()
    ctx_clean = str(context or "").strip()
    ans_clean = str(answer or "").strip()

    is_decl = QuestionGenerator.is_declarative_statement(q_clean)
    has_interrogative = bool(q_clean) and not is_decl
    has_q_mark = q_clean.endswith("?")
    word_count = len(q_clean.split())
    grammatical = has_q_mark and has_interrogative and len(q_clean) >= 8 and word_count >= 3

    leaks_ans = QuestionGenerator.leaks_answer(q_clean, ans_clean)

    q_toks = _word_tokens(q_clean)
    ctx_toks = _word_tokens(ctx_clean)
    if q_toks and ctx_toks:
        copy_ratio = len(q_toks.intersection(ctx_toks)) / len(q_toks)
    else:
        copy_ratio = 0.0
    context_relevant = copy_ratio >= 0.30
    high_context_copy = copy_ratio >= 0.85 and word_count >= 6

    reasons: List[str] = []
    if len(q_clean) < 8 or word_count < 3:
        reasons.append("too_short")
    if is_decl:
        reasons.append("declarative_statement")
    if not has_q_mark:
        reasons.append("missing_question_mark")
    if leaks_ans:
        reasons.append("answer_leakage")
    if has_repeated_wh_words(q_clean):
        reasons.append("repeated_wh_words")
    malformed, _ = is_title_or_malformed_question(q_clean)
    if malformed:
        reasons.append("malformed_or_title")
    if ctx_clean and ans_clean:
        consistent, _ = check_answer_question_consistency(q_clean, ans_clean, ctx_clean)
        if not consistent:
            reasons.append("answer_question_inconsistent")

    return {
        "has_interrogative": has_interrogative,
        "has_question_mark": has_q_mark,
        "is_grammatically_sound": grammatical,
        "has_answer_leak": leaks_ans,
        "context_relevance": context_relevant,
        "context_copy_ratio": round(copy_ratio, 4),
        "high_context_copy": high_context_copy,
        "quizgen_passed": len(reasons) == 0,
        "failure_reasons": reasons,
    }


def evaluate_prediction_variant(
    prediction_rows: Sequence[Dict[str, Any]],
    prediction_field: str,
    variant_name: str,
    compute_bertscore: bool = True,
) -> QGMetricBundle:
    """Computes NLG overlap + QuizGen quality metrics for either raw or processed predictions."""
    total = len(prediction_rows)
    if total == 0:
        raise ValueError(f"Cannot evaluate empty prediction set for variant '{variant_name}'.")

    preds = [str(row.get(prediction_field, "")).strip() for row in prediction_rows]
    refs = [str(row.get("reference_question", "")).strip() for row in prediction_rows]
    contexts = [str(row.get("context", "")).strip() for row in prediction_rows]
    answers = [str(row.get("answer", "")).strip() for row in prediction_rows]

    # SacreBLEU and ROUGE
    bleu_res = sacrebleu.corpus_bleu(preds, [refs])
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)
    r1_vals: List[float] = []
    r2_vals: List[float] = []
    rl_vals: List[float] = []
    for pred, ref in zip(preds, refs):
        scores = scorer.score(ref, pred)
        r1_vals.append(scores["rouge1"].fmeasure)
        r2_vals.append(scores["rouge2"].fmeasure)
        rl_vals.append(scores["rougeL"].fmeasure)

    em_count = sum(1 for pred, ref in zip(preds, refs) if _normalize_em(pred) == _normalize_em(ref))

    if compute_bertscore:
        bert_f1, bert_avail, bert_note = _compute_optional_bertscore(preds, refs)
    else:
        bert_f1, bert_avail, bert_note = None, False, "BERTScore disabled for this run."

    interrogative_count = 0
    qmark_count = 0
    grammatical_count = 0
    leak_count = 0
    rel_count = 0
    copy_ratios: List[float] = []
    high_copy_count = 0
    passed_count = 0
    reason_counts: Counter[str] = Counter()

    for pred, ctx, ans in zip(preds, contexts, answers):
        diag = diagnose_prediction_quality(pred, ctx, ans)
        interrogative_count += int(diag["has_interrogative"])
        qmark_count += int(diag["has_question_mark"])
        grammatical_count += int(diag["is_grammatically_sound"])
        leak_count += int(diag["has_answer_leak"])
        rel_count += int(diag["context_relevance"])
        copy_ratios.append(float(diag["context_copy_ratio"]))
        high_copy_count += int(diag["high_context_copy"])
        passed_count += int(diag["quizgen_passed"])
        reason_counts.update(diag["failure_reasons"])

    pct = lambda n: round((n / total) * 100.0, 2)
    return QGMetricBundle(
        variant=variant_name,
        total_samples=total,
        bleu_score=round(float(bleu_res.score), 2),
        rouge_1=round(float(np.mean(r1_vals)) * 100.0, 2),
        rouge_2=round(float(np.mean(r2_vals)) * 100.0, 2),
        rouge_l=round(float(np.mean(rl_vals)) * 100.0, 2),
        exact_match_pct=pct(em_count),
        bert_score_f1=bert_f1,
        bert_score_available=bert_avail,
        bert_score_note=bert_note,
        interrogative_pct=pct(interrogative_count),
        question_mark_pct=pct(qmark_count),
        grammatical_validity_pct=pct(grammatical_count),
        answer_leakage_pct=pct(leak_count),
        context_relevance_pct=pct(rel_count),
        mean_context_copy_pct=round(float(np.mean(copy_ratios)) * 100.0, 2),
        high_context_copy_pct=pct(high_copy_count),
        quizgen_quality_pass_pct=pct(passed_count),
        failure_reason_counts=dict(sorted(reason_counts.items())),
    )


def evaluate_predictions_payload(
    predictions_payload: Dict[str, Any],
    compute_bertscore: bool = True,
    save_report: bool = True,
    output_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Evaluates raw and processed QG variants from one inference payload."""
    model_key = str(predictions_payload["model_key"])
    subset_name = str(predictions_payload.get("subset_name", "test_full"))
    rows = predictions_payload["predictions"]

    raw_metrics = evaluate_prediction_variant(
        rows,
        prediction_field="raw_prediction",
        variant_name="raw",
        compute_bertscore=compute_bertscore,
    )
    processed_metrics = evaluate_prediction_variant(
        rows,
        prediction_field="processed_prediction",
        variant_name="processed",
        compute_bertscore=compute_bertscore,
    )

    result: Dict[str, Any] = {
        "model_key": model_key,
        "display_name": predictions_payload.get("display_name", model_key),
        "subset_name": subset_name,
        "total_samples": len(rows),
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "timing": predictions_payload.get("timing", {}),
        "model_metadata": predictions_payload.get("model_metadata", {}),
        "decoding_settings": predictions_payload.get("decoding_settings", {}),
        "raw": raw_metrics.to_dict(),
        "processed": processed_metrics.to_dict(),
        "postprocessing_delta": {
            "grammatical_validity_pct_gain": round(
                processed_metrics.grammatical_validity_pct - raw_metrics.grammatical_validity_pct, 2
            ),
            "question_mark_pct_gain": round(
                processed_metrics.question_mark_pct - raw_metrics.question_mark_pct, 2
            ),
            "quizgen_quality_pass_pct_gain": round(
                processed_metrics.quizgen_quality_pass_pct - raw_metrics.quizgen_quality_pass_pct, 2
            ),
            "bleu_delta": round(processed_metrics.bleu_score - raw_metrics.bleu_score, 2),
        },
    }

    if save_report:
        target_dir = Path(output_dir or (COMPARISON_OUTPUT_DIR / "metrics")).resolve()
        target_dir.mkdir(parents=True, exist_ok=True)
        out_path = target_dir / f"{model_key}_{subset_name}_qg_metrics.json"
        out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        result["metrics_file"] = str(out_path)
        logger.info("Saved QG evaluation metrics for '%s' (%s) to %s", model_key, subset_name, out_path)

    return result


def evaluate_full_and_sensitivity_from_predictions(
    full_predictions_payload: Dict[str, Any],
    dataset_loader: Optional[ComparisonDatasetLoader] = None,
    compute_bertscore: bool = True,
    save_report: bool = True,
    output_dir: Optional[Path] = None,
) -> Dict[str, Dict[str, Any]]:
    """Evaluates primary 884-row test_full and 878-row zero-question-overlap sensitivity slice."""
    loader = dataset_loader or ComparisonDatasetLoader()
    sens_records = loader.get_test_pairs(exclude_train_val_question_overlap=True)
    sens_indices = {r.index for r in sens_records}

    full_eval = evaluate_predictions_payload(
        full_predictions_payload,
        compute_bertscore=compute_bertscore,
        save_report=save_report,
        output_dir=output_dir,
    )

    sens_rows = [
        row for row in full_predictions_payload["predictions"] if row["index"] in sens_indices
    ]
    sens_payload = {
        **full_predictions_payload,
        "subset_name": "test_sensitivity",
        "total_samples": len(sens_rows),
        "predictions": sens_rows,
    }
    sens_eval = evaluate_predictions_payload(
        sens_payload,
        compute_bertscore=compute_bertscore,
        save_report=save_report,
        output_dir=output_dir,
    )
    return {"test_full": full_eval, "test_sensitivity": sens_eval}
