"""QuizGen AI - Phase 2: Transformer-Based Question Generation.

Provides complete tools for:
- SciQ dataset loading and validation (`SciQDatasetLoader`)
- Sequence-to-sequence data preparation (`QuestionDataPreparator`, `PreparedExample`)
- T5 tokenization with label masking (`QuestionTokenizer`)
- Model loading, device detection, and serialization (`load_qg_model`, `save_qg_model`, `get_device`)
- T5 fine-tuning engine with validation checkpointing and logging (`QuestionGenerationTrainer`, `TrainingConfig`)
- Evaluation with SacreBLEU, ROUGE-1/2/L, and Exact Match (`QuestionGenerationEvaluator`, `EvaluationResult`)
- Production inference engine with beam search (`QuestionGenerator`, `GenerationResult`)
- Seamless integration with Phase 1 NLP pipeline output (`Phase1Phase2Integrator`, `QuestionContextPair`)
"""

from src.question_generation.dataset_loader import SciQDatasetLoader
from src.question_generation.data_preparation import (
    PreparedExample,
    QuestionDataPreparator,
)
from src.question_generation.tokenizer import QuestionTokenizer
from src.question_generation.model_loader import (
    get_device,
    load_qg_model,
    save_qg_model,
)
from src.question_generation.train import (
    QuestionGenerationTrainer,
    TrainingConfig,
)
from src.question_generation.evaluate import (
    EvaluationResult,
    QuestionGenerationEvaluator,
)
from src.question_generation.inference import (
    GenerationResult,
    QuestionGenerator,
)
from src.question_generation.integration import (
    Phase1Phase2Integrator,
    QuestionContextPair,
)

__all__ = [
    "SciQDatasetLoader",
    "QuestionDataPreparator",
    "PreparedExample",
    "QuestionTokenizer",
    "get_device",
    "load_qg_model",
    "save_qg_model",
    "TrainingConfig",
    "QuestionGenerationTrainer",
    "EvaluationResult",
    "QuestionGenerationEvaluator",
    "GenerationResult",
    "QuestionGenerator",
    "Phase1Phase2Integrator",
    "QuestionContextPair",
]
