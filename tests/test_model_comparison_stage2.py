"""Unit and integration smoke tests for Phase 4 Stage 2 comparative evaluation."""

import json
from pathlib import Path
from unittest.mock import MagicMock

import torch

from src.config import PROJECT_ROOT
from src.model_comparison import (
    ComparisonDatasetLoader,
    ComparisonInferenceRunner,
    build_comparison_report,
    evaluate_full_and_sensitivity_from_predictions,
    evaluate_model_end_to_end_mcqs,
    evaluate_prediction_variant,
    evaluate_predictions_payload,
    run_test_inference_with_sensitivity,
)


def test_primary_884_and_sensitivity_878_counts():
    """Verifies exact primary (884) and zero-question-overlap sensitivity (878) split sizes."""
    loader = ComparisonDatasetLoader()
    full_test = loader.get_test_pairs(exclude_train_val_question_overlap=False)
    sens_test = loader.get_test_pairs(exclude_train_val_question_overlap=True)

    assert len(full_test) == 884
    assert len(sens_test) == 878
    assert len(full_test) - len(sens_test) == 6


def test_inference_smoke_baseline_t5_small_and_exports(tmp_path: Path):
    """Runs batched inference smoke check on baseline T5-small and checks raw/processed outputs."""
    out = run_test_inference_with_sensitivity(
        model_key="t5_small",
        batch_size=4,
        limit=8,
        device="cpu",
        output_dir=tmp_path / "predictions",
        save_predictions=True,
    )

    full_payload = out["test_full"]
    sens_payload = out["test_sensitivity"]
    assert full_payload["total_samples"] == 8
    assert sens_payload["total_samples"] <= 8
    assert Path(full_payload["predictions_file"]).is_file()
    assert Path(sens_payload["predictions_file"]).is_file()

    for item in full_payload["predictions"]:
        assert item["prompt"].startswith("generate question: context:")
        assert " answer: " in item["prompt"]
        assert isinstance(item["raw_prediction"], str) and item["raw_prediction"].strip()
        assert isinstance(item["processed_prediction"], str) and item["processed_prediction"].endswith("?")


def test_evaluation_raw_vs_processed_and_sensitivity(tmp_path: Path):
    """Verifies raw vs post-processed NLG + QuizGen linguistic metric bundles."""
    loader = ComparisonDatasetLoader()
    sens_records = loader.get_test_pairs(exclude_train_val_question_overlap=True)
    sens_first_idx = sens_records[0].index
    all_test = loader.get_test_pairs(exclude_train_val_question_overlap=False)
    overlap_idx = next(r.index for r in all_test if r.index not in {s.index for s in sens_records})

    sample_payload = {
        "model_key": "t5_base",
        "display_name": "T5-base",
        "subset_name": "test_full",
        "timing": {"mean_latency_ms_per_sample": 12.5},
        "model_metadata": {"total_params": 222_903_552},
        "decoding_settings": {"num_beams": 4},
        "predictions": [
            {
                "index": sens_first_idx,
                "split": "test",
                "context": "Mitochondria generate ATP molecules through cellular respiration.",
                "answer": "ATP",
                "reference_question": "What molecule do mitochondria generate through cellular respiration?",
                "raw_prediction": "what molecule do mitochondria generate through cellular respiration",
                "processed_prediction": "What molecule do mitochondria generate through cellular respiration?",
            },
            {
                "index": overlap_idx,
                "split": "test",
                "context": "Plants use sunlight during photosynthesis to make glucose.",
                "answer": "sunlight",
                "reference_question": "What do plants use during photosynthesis to make glucose?",
                "raw_prediction": "plants use sunlight during photosynthesis",
                "processed_prediction": "What do plants use during photosynthesis to make glucose?",
            },
        ],
    }

    evaluated = evaluate_full_and_sensitivity_from_predictions(
        sample_payload,
        dataset_loader=loader,
        compute_bertscore=True,
        save_report=True,
        output_dir=tmp_path / "metrics",
    )

    full_eval = evaluated["test_full"]
    sens_eval = evaluated["test_sensitivity"]
    assert full_eval["total_samples"] == 2
    assert sens_eval["total_samples"] == 1
    assert full_eval["processed"]["grammatical_validity_pct"] > full_eval["raw"]["grammatical_validity_pct"]
    assert full_eval["processed"]["question_mark_pct"] == 100.0
    assert full_eval["raw"]["question_mark_pct"] == 0.0
    assert full_eval["raw"]["bert_score_available"] is False
    assert "N/A" in full_eval["raw"]["bert_score_note"]
    assert Path(full_eval["metrics_file"]).is_file()
    assert Path(sens_eval["metrics_file"]).is_file()


def test_end_to_end_mcq_evaluation_baseline_smoke(tmp_path: Path):
    """Runs end-to-end PDF + DOCX MCQ evaluation on read-only T5-small baseline."""
    mcq_eval = evaluate_model_end_to_end_mcqs(
        model_key_or_spec="t5_small",
        document_paths=[
            PROJECT_ROOT / "sample_lecture_notes.pdf",
            PROJECT_ROOT / "tests" / "fixtures" / "earth_space_biology_notes.docx",
        ],
        max_questions=4,
        device="cpu",
        save_report=True,
        output_dir=tmp_path / "mcq_eval",
    )

    agg = mcq_eval["aggregate"]
    assert agg["documents_count"] == 2
    assert agg["total_mcqs_processed"] > 0
    if agg["accepted_mcqs"] > 0:
        assert agg["four_unique_options_compliance_pct"] == 100.0
        assert agg["single_correct_answer_compliance_pct"] == 100.0
    assert Path(mcq_eval["mcq_eval_file"]).is_file()


def test_comparison_report_builder_exports_json_and_markdown(tmp_path: Path):
    """Verifies consolidated comparison report handles partial/pending models honestly."""
    raw_bundle = evaluate_prediction_variant(
        [
            {
                "context": "Protons carry positive electric charge in the nucleus.",
                "answer": "positive electric charge",
                "reference_question": "What charge do protons carry?",
                "raw_prediction": "What charge do protons carry?",
                "processed_prediction": "What charge do protons carry?",
            }
        ],
        prediction_field="raw_prediction",
        variant_name="raw",
        compute_bertscore=False,
    ).to_dict()

    fake_qg_entry = {
        "total_samples": 884,
        "timing": {"mean_latency_ms_per_sample": 40.0},
        "raw": raw_bundle,
        "processed": {**raw_bundle, "variant": "processed"},
    }
    report = build_comparison_report(
        comparison_dir=tmp_path / "comparison",
        qg_results_by_model={
            "t5_small": {
                "test_full": fake_qg_entry,
                "test_sensitivity": {**fake_qg_entry, "total_samples": 878},
            }
        },
        mcq_results_by_model={},
        save_files=True,
    )

    assert report["comparison_complete"] is False
    assert report["pending_models"] == ["t5_base", "flan_t5_base", "bart_base"]
    json_file = Path(report["report_json_file"])
    md_file = Path(report["report_md_file"])
    assert json_file.is_file()
    assert md_file.is_file()

    md_text = md_file.read_text(encoding="utf-8")
    assert "Primary Held-Out Test Set (884 rows)" in md_text
    assert "Sensitivity Subset (878 rows" in md_text
    assert "Raw Model Output" in md_text
    assert "Post-Processed Output" in md_text
    assert "pending_training" in md_text
