"""Comparative Transformer evaluation framework for QuizGen AI (Stage 1 & Stage 2)."""

from src.model_comparison.comparison_report import build_comparison_report
from src.model_comparison.dataset_loader import (
    ComparisonDatasetLoader,
    CrossSplitOverlap,
    DatasetIntegrityReport,
    PreparedQARecord,
    SplitStats,
)
from src.model_comparison.evaluation import (
    QGMetricBundle,
    diagnose_prediction_quality,
    evaluate_full_and_sensitivity_from_predictions,
    evaluate_prediction_variant,
    evaluate_predictions_payload,
)
from src.model_comparison.mcq_evaluation import (
    DEFAULT_EVALUATION_DOCUMENTS,
    ComparisonQuestionGenerator,
    DocumentMCQMetrics,
    evaluate_model_end_to_end_mcqs,
)
from src.model_comparison.model_config import (
    COMPARISON_OUTPUT_DIR,
    DEFAULT_DECODING_SETTINGS,
    EXPERIMENTS_TRAINING_DIR,
    MODEL_REGISTRY,
    DecodingSettings,
    ModelSpec,
    TrainingHyperparameters,
    format_qg_prompt,
    get_comparison_manifest,
    get_model_spec,
    list_model_specs,
)
from src.model_comparison.model_inference import (
    ComparisonInferenceRunner,
    InferencePredictionRecord,
    postprocess_generated_question,
    run_test_inference_with_sensitivity,
)
from src.model_comparison.model_loader import (
    LoadedComparisonModel,
    assert_writable_checkpoint_dir,
    has_local_checkpoint,
    inspect_baseline_provenance,
    load_comparison_model,
)

__all__ = [
    "COMPARISON_OUTPUT_DIR",
    "ComparisonDatasetLoader",
    "ComparisonInferenceRunner",
    "ComparisonQuestionGenerator",
    "CrossSplitOverlap",
    "DEFAULT_DECODING_SETTINGS",
    "DEFAULT_EVALUATION_DOCUMENTS",
    "DatasetIntegrityReport",
    "DecodingSettings",
    "DocumentMCQMetrics",
    "EXPERIMENTS_TRAINING_DIR",
    "InferencePredictionRecord",
    "LoadedComparisonModel",
    "MODEL_REGISTRY",
    "ModelSpec",
    "PreparedQARecord",
    "QGMetricBundle",
    "SplitStats",
    "TrainingHyperparameters",
    "assert_writable_checkpoint_dir",
    "build_comparison_report",
    "diagnose_prediction_quality",
    "evaluate_full_and_sensitivity_from_predictions",
    "evaluate_model_end_to_end_mcqs",
    "evaluate_prediction_variant",
    "evaluate_predictions_payload",
    "format_qg_prompt",
    "get_comparison_manifest",
    "get_model_spec",
    "has_local_checkpoint",
    "inspect_baseline_provenance",
    "list_model_specs",
    "load_comparison_model",
    "postprocess_generated_question",
    "run_test_inference_with_sensitivity",
]
