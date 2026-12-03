"""Consolidated comparative reporting (JSON + Markdown) across Transformer models."""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
from typing import Any, Dict, List, Optional

import torch
import transformers

from src.config import get_logger
from src.model_comparison.dataset_loader import ComparisonDatasetLoader
from src.model_comparison.model_config import (
    COMPARISON_OUTPUT_DIR,
    DEFAULT_DECODING_SETTINGS,
    UNIFIED_PROMPT_TEMPLATE,
    get_comparison_manifest,
    list_model_specs,
)
from src.model_comparison.model_loader import has_local_checkpoint, inspect_baseline_provenance

logger = get_logger("ComparisonReport")


def _load_json_if_present(path: Path) -> Optional[Dict[str, Any]]:
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _collect_environment_info() -> Dict[str, Any]:
    return {
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "transformers_version": transformers.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "cpu_count": os.cpu_count(),
    }


def _fmt_num(val: Optional[float], suffix: str = "") -> str:
    if val is None:
        return "N/A"
    return f"{val:.2f}{suffix}"


def _build_qg_table_rows(
    specs: List[Any],
    qg_results: Dict[str, Dict[str, Dict[str, Any]]],
    subset_key: str,
    variant_key: str,
) -> List[str]:
    lines = [
        "| Model | Checkpoint Status | Samples | BLEU | ROUGE-1 | ROUGE-2 | ROUGE-L | EM (%) | BERTScore F1 | Gram. Valid (%) | QuizGen Pass (%) | Answer Leak (%) | Latency (ms/sample) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for spec in specs:
        sub_entry = qg_results.get(spec.key, {}).get(subset_key)
        if not sub_entry:
            lines.append(
                f"| {spec.display_name} | pending_training | - | - | - | - | - | - | - | - | - | - | - |"
            )
            continue
        metrics = sub_entry[variant_key]
        timing = sub_entry.get("timing", {})
        bert_str = _fmt_num(metrics.get("bert_score_f1")) if metrics.get("bert_score_available") else "N/A"
        lines.append(
            "| {name} | evaluated | {n} | {bleu} | {r1} | {r2} | {rl} | {em} | {bert} | {gram} | {qg} | {leak} | {lat} |".format(
                name=spec.display_name,
                n=metrics["total_samples"],
                bleu=_fmt_num(metrics["bleu_score"]),
                r1=_fmt_num(metrics["rouge_1"]),
                r2=_fmt_num(metrics["rouge_2"]),
                rl=_fmt_num(metrics["rouge_l"]),
                em=_fmt_num(metrics["exact_match_pct"]),
                bert=bert_str,
                gram=_fmt_num(metrics["grammatical_validity_pct"]),
                qg=_fmt_num(metrics["quizgen_quality_pass_pct"]),
                leak=_fmt_num(metrics["answer_leakage_pct"]),
                lat=_fmt_num(timing.get("mean_latency_ms_per_sample")),
            )
        )
    return lines


def _build_mcq_table_rows(
    specs: List[Any],
    mcq_results: Dict[str, Dict[str, Any]],
) -> List[str]:
    lines = [
        "| Model | Status | Docs | Candidate Qs | Accepted MCQs | Rejected MCQs | Acceptance Rate (%) | 4-Unique Options (%) | 1 Correct Ans (%) | Mean Val Score | Runtime (s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for spec in specs:
        entry = mcq_results.get(spec.key)
        if not entry:
            lines.append(
                f"| {spec.display_name} | pending_training | - | - | - | - | - | - | - | - | - |"
            )
            continue
        agg = entry["aggregate"]
        lines.append(
            "| {name} | evaluated | {docs} | {cand} | {acc} | {rej} | {rate} | {u4} | {c1} | {score} | {rt} |".format(
                name=spec.display_name,
                docs=agg["documents_count"],
                cand=agg["total_generated_questions"],
                acc=agg["accepted_mcqs"],
                rej=agg["rejected_mcqs"],
                rate=_fmt_num(agg["acceptance_rate_pct"]),
                u4=_fmt_num(agg["four_unique_options_compliance_pct"]),
                c1=_fmt_num(agg["single_correct_answer_compliance_pct"]),
                score=_fmt_num(agg["mean_validation_score"]),
                rt=_fmt_num(agg["total_runtime_seconds"]),
            )
        )
    return lines


def build_comparison_report(
    comparison_dir: Optional[Path] = None,
    qg_results_by_model: Optional[Dict[str, Dict[str, Dict[str, Any]]]] = None,
    mcq_results_by_model: Optional[Dict[str, Dict[str, Any]]] = None,
    dataset_loader: Optional[ComparisonDatasetLoader] = None,
    save_files: bool = True,
) -> Dict[str, Any]:
    """Builds consolidated JSON + Markdown reports across all candidate Seq2Seq models."""
    base_dir = Path(comparison_dir or COMPARISON_OUTPUT_DIR).resolve()
    metrics_dir = base_dir / "metrics"
    mcq_dir = base_dir / "mcq_eval"

    specs = list_model_specs(include_baseline=True)
    loader = dataset_loader or ComparisonDatasetLoader()
    integrity = loader.validate_split_integrity().to_dict()
    alignment = loader.audit_baseline_dataset_alignment()
    baseline_provenance = inspect_baseline_provenance()
    manifest = get_comparison_manifest()
    env_info = _collect_environment_info()

    qg_data: Dict[str, Dict[str, Dict[str, Any]]] = dict(qg_results_by_model or {})
    mcq_data: Dict[str, Dict[str, Any]] = dict(mcq_results_by_model or {})

    for spec in specs:
        if spec.key not in qg_data:
            model_qg: Dict[str, Dict[str, Any]] = {}
            for subset_key in ("test_full", "test_sensitivity"):
                loaded_sub = _load_json_if_present(metrics_dir / f"{spec.key}_{subset_key}_qg_metrics.json")
                if loaded_sub is not None:
                    model_qg[subset_key] = loaded_sub
            if model_qg:
                qg_data[spec.key] = model_qg

        if spec.key not in mcq_data:
            loaded_mcq = _load_json_if_present(mcq_dir / f"{spec.key}_mcq_eval.json")
            if loaded_mcq is not None:
                mcq_data[spec.key] = loaded_mcq

    evaluated_models = [s.key for s in specs if s.key in qg_data or s.key in mcq_data]
    pending_models = [s.key for s in specs if s.key not in evaluated_models]
    comparison_complete = len(pending_models) == 0

    model_statuses = {
        spec.key: {
            "display_name": spec.display_name,
            "checkpoint_dir": str(spec.checkpoint_dir),
            "checkpoint_present": has_local_checkpoint(spec.checkpoint_dir),
            "is_baseline_readonly": spec.is_baseline_readonly,
            "qg_evaluated_subsets": sorted(qg_data.get(spec.key, {}).keys()),
            "mcq_evaluated": spec.key in mcq_data,
            "status": "evaluated" if spec.key in evaluated_models else "pending_training",
            "config_difference_note": spec.config_difference_note,
        }
        for spec in specs
    }

    report_payload: Dict[str, Any] = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "comparison_complete": comparison_complete,
        "evaluated_models": evaluated_models,
        "pending_models": pending_models,
        "status_note": (
            "All candidate models evaluated."
            if comparison_complete
            else (
                "Preliminary Baseline Report Only: candidate models "
                f"{pending_models} are pending Stage 3 training and checkpoint evaluation. "
                "No overall winning model can be declared yet."
            )
        ),
        "environment": env_info,
        "shared_contract": {
            "prompt_template": UNIFIED_PROMPT_TEMPLATE,
            "decoding_settings": DEFAULT_DECODING_SETTINGS.to_dict(),
        },
        "dataset_integrity": integrity,
        "baseline_dataset_alignment": alignment,
        "baseline_provenance": baseline_provenance,
        "comparison_manifest": manifest,
        "model_statuses": model_statuses,
        "qg_evaluation": qg_data,
        "mcq_evaluation": mcq_data,
    }

    md_lines: List[str] = [
        "# QuizGen AI — Comparative Transformer Evaluation Report",
        "",
        f"- **Generated (UTC):** `{report_payload['generated_at_utc']}`",
        f"- **Status:** {'Complete (4/4 models)' if comparison_complete else 'Preliminary — Pending Stage 3 Training (' + ', '.join(pending_models) + ')'}",
        f"- **Environment:** Python `{env_info['python_version']}`, PyTorch `{env_info['torch_version']}`, Transformers `{env_info['transformers_version']}`, CUDA `{env_info['cuda_available']}`",
        "",
        "## 1. Shared Experimental Contract & Documented Hyperparameter Differences",
        f"- **Unified Prompt:** `{UNIFIED_PROMPT_TEMPLATE}`",
        f"- **Shared Decoding:** `num_beams={DEFAULT_DECODING_SETTINGS.num_beams}`, `max_input_length={DEFAULT_DECODING_SETTINGS.max_input_length}`, `max_new_tokens={DEFAULT_DECODING_SETTINGS.max_new_tokens}`, `no_repeat_ngram_size={DEFAULT_DECODING_SETTINGS.no_repeat_ngram_size}`, `length_penalty={DEFAULT_DECODING_SETTINGS.length_penalty}`, `do_sample={DEFAULT_DECODING_SETTINGS.do_sample}`",
        "",
        "| Model | Base HF ID | Checkpoint Present | LR | Epochs | Eff. Batch Size | Precision | Documented Differences |",
        "|---|---|---|---:|---:|---:|---|---|",
    ]
    for spec in specs:
        tc = spec.training_config
        md_lines.append(
            f"| {spec.display_name} | `{spec.hf_model_id}` | `{model_statuses[spec.key]['checkpoint_present']}` | `{tc.learning_rate}` | {tc.num_train_epochs} | {tc.effective_batch_size} | `{tc.precision}` | {spec.config_difference_note} |"
        )

    md_lines.extend(
        [
            "",
            "## 2. Dataset Integrity & Baseline T5-small Provenance",
            f"- **Prepared Splits (Read-Only):** `train={integrity['split_stats']['train']['num_rows']}`, `validation={integrity['split_stats']['validation']['num_rows']}`, `test={integrity['split_stats']['test']['num_rows']}`",
            f"- **Cross-Split Triplet Overlap:** `{integrity['has_cross_split_triplet_overlap']}` | **Question Overlap (Distinct Contexts):** `train∩val={integrity['cross_split_overlaps'][0]['question_text_overlap']}`, `train∩test={integrity['cross_split_overlaps'][1]['question_text_overlap']}`, `val∩test={integrity['cross_split_overlaps'][2]['question_text_overlap']}`",
            f"- **Baseline Provenance Verified Exact:** `{baseline_provenance.get('provenance_verified_exact')}` — {baseline_provenance.get('provenance_limitation', '')}",
            "",
            "## 3. Question Generation Evaluation — Primary Held-Out Test Set (884 rows)",
            "### 3A. Raw Model Output (Before QuizGen Post-Processing)",
            *_build_qg_table_rows(specs, qg_data, "test_full", "raw"),
            "",
            "### 3B. Post-Processed Output (After QuizGen Rules & WH-Normalization)",
            *_build_qg_table_rows(specs, qg_data, "test_full", "processed"),
            "",
            "## 4. Question Generation Evaluation — Sensitivity Subset (878 rows, Excluding 6 Train-Question Overlaps)",
            "### 4A. Raw Model Output (Sensitivity)",
            *_build_qg_table_rows(specs, qg_data, "test_sensitivity", "raw"),
            "",
            "### 4B. Post-Processed Output (Sensitivity)",
            *_build_qg_table_rows(specs, qg_data, "test_sensitivity", "processed"),
            "",
            "## 5. End-to-End Document-to-MCQ Pipeline Evaluation",
            *_build_mcq_table_rows(specs, mcq_data),
            "",
            "## 6. Notes & Limitations",
            f"- {report_payload['status_note']}",
            "- `bert_score` availability is explicitly reported per metric bundle (`N/A` if not installed locally).",
            "- Existing `models/t5_sciq_finetuned/best_model/` weights and `dataset/processed/` splits remain strictly read-only.",
            "",
        ]
    )

    markdown_text = "\n".join(md_lines)
    report_payload["markdown_preview"] = markdown_text

    if save_files:
        base_dir.mkdir(parents=True, exist_ok=True)
        json_path = base_dir / "comparison_report.json"
        md_path = base_dir / "comparison_report.md"
        json_payload = {k: v for k, v in report_payload.items() if k != "markdown_preview"}
        json_path.write_text(json.dumps(json_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        md_path.write_text(markdown_text, encoding="utf-8")
        report_payload["report_json_file"] = str(json_path)
        report_payload["report_md_file"] = str(md_path)
        logger.info("Saved consolidated comparison report to %s and %s", json_path, md_path)

    return report_payload
