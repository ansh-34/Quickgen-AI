"""Notebook Generation Script for QuizGen AI Phase 2.

Generates:
1. notebooks/04_question_generation_data.ipynb
2. notebooks/05_t5_fine_tuning.ipynb (Google Colab GPU compatible)
3. notebooks/06_question_generation_evaluation.ipynb
"""

from pathlib import Path
import json

def md_cell(text: str):
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip().split("\n")]
    }

def code_cell(code: str):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.strip().split("\n")]
    }

notebooks_dir = Path("notebooks")
notebooks_dir.mkdir(parents=True, exist_ok=True)

# ==========================================
# 1. 04_question_generation_data.ipynb
# ==========================================
nb4_cells = [
    md_cell("""# QuizGen AI - Phase 2: Notebook 04
## Dataset Exploration, Formatting & Tokenization for Question Generation

### Overview
In Phase 1, we extracted educational passages, cleaned the text, identified linguistic entities, and extracted high-salience sentences and keywords.
Now in Phase 2, our objective is **Sequence-to-Sequence Question Generation (QG)** using a Transformer model (T5).

### Key Concepts Covered:
1. **The Question Generation Formulation**: Formulating QA inversion as conditional text generation.
2. **SciQ Dataset Structure**: Inspecting official train (11,679), validation (1,000), and test (1,000) splits.
3. **Data Quality & Filtering**: Filtering missing contexts and duplicates.
4. **T5 Prefix Prompt Engineering**: Structuring inputs as `generate question: context: {context} answer: {answer}`.
5. **Tokenization & Masking**: Applying sentencepiece subword tokenization and `-100` label masking for PyTorch `CrossEntropyLoss`."""),
    
    code_cell("""import os
import sys
from pathlib import Path

# Add project root to sys.path
PROJECT_ROOT = Path("..").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import matplotlib.pyplot as plt
from src.question_generation.dataset_loader import SciQDatasetLoader
from src.question_generation.data_preparation import QuestionDataPreparator
from src.question_generation.tokenizer import QuestionTokenizer

print("QuizGen AI Phase 2 modules loaded successfully.")"""),

    md_cell("""### 1. Loading the Official SciQ Dataset
We load the official splits:
- **Train**: 11,679 records
- **Validation**: 1,000 records
- **Test**: 1,000 records"""),

    code_cell("""loader = SciQDatasetLoader()
splits = loader.load_splits()
summary = loader.get_summary()

for split_name, count in summary.items():
    print(f"Split: {split_name:<12} | Records: {count:,}")"""),

    md_cell("""### 2. Inspecting Raw SciQ Records
Each record contains:
- `support`: The background scientific context passage
- `correct_answer`: The key scientific entity or fact
- `question`: The human-authored question
- `distractor1, distractor2, distractor3`: Multiple-choice foils (handled in Phase 3)"""),

    code_cell("""train_df = loader.get_split_as_dataframe("train")
print("SciQ Columns:", train_df.columns.tolist())
display_cols = ["support", "correct_answer", "question"]
train_df[display_cols].head(3)"""),

    md_cell("""### 3. Cleaning, Filtering & Formatting for T5
Notice that in the raw SciQ dataset, ~10-11% of questions have an empty `support` passage.
Because our question generator strictly generates questions *grounded in context*, we filter out records with missing context or answers."""),

    code_cell("""preparator = QuestionDataPreparator()
prep_summary = preparator.prepare_and_save_all(loader)

for split_name, stats in prep_summary.items():
    print(f"--- Split: {split_name.upper()} ---")
    print(f"  Initial records:      {stats['initial_records']:,}")
    print(f"  Filtered empty/short: {stats['filtered_missing_or_short']:,}")
    print(f"  Filtered duplicates:  {stats['filtered_duplicates']:,}")
    print(f"  Valid records kept:   {stats['valid_records']:,}")"""),

    md_cell("""### 4. Sequence-to-Sequence Formatting
For T5 conditional generation, every sample is converted to:
- **Input**: `generate question: context: {support} answer: {correct_answer}`
- **Target**: `{question}`"""),

    code_cell("""sample_row = train_df.iloc[0]
formatted_input = QuestionDataPreparator.format_input(sample_row["support"], sample_row["correct_answer"])
formatted_target = QuestionDataPreparator.format_target(sample_row["question"])

print("--- Formatted Input ---")
print(formatted_input)
print("\n--- Formatted Target ---")
print(formatted_target)"""),

    md_cell("""### 5. Subword Tokenization & Label Masking
T5 uses SentencePiece subword tokenization with a 32,100 vocabulary.
Crucially, all padding tokens in the target labels must be replaced with `-100` so that `CrossEntropyLoss` ignores padding positions during backpropagation."""),

    code_cell("""tokenizer = QuestionTokenizer(model_name="google-t5/t5-small")

encoded = tokenizer.encode_input(
    context="Photosynthesis converts solar light into chemical energy inside chloroplasts.",
    answer="chloroplasts"
)

print("Input IDs shape:       ", encoded["input_ids"].shape)
print("Attention Mask shape:   ", encoded["attention_mask"].shape)
print("First 15 input tokens:  ", encoded["input_ids"][0][:15].tolist())

# Decode tokens back
print("Decoded reconstruction: ", tokenizer.decode(encoded["input_ids"][0]))"""),

    md_cell("""### Conclusion
The dataset is now cleaned, formatted into T5 prompts, and saved to `dataset/processed/question_generation/`.
Next, proceed to `05_t5_fine_tuning.ipynb` for model training.""")
]

# ==========================================
# 2. 05_t5_fine_tuning.ipynb
# ==========================================
nb5_cells = [
    md_cell("""# QuizGen AI - Phase 2: Notebook 05
## Fine-Tuning T5 for Question Generation (Google Colab / Local GPU)

### Overview
This notebook fine-tunes **T5-small** (`google-t5/t5-small`, 60.5M parameters) on the prepared SciQ dataset for sequence-to-sequence question generation.

### Run in Google Colab
If running on Google Colab, select: **Runtime > Change runtime type > Hardware accelerator: GPU (T4 or higher)**."""),

    code_cell("""# Google Colab Setup (uncomment if running in Colab)
# !git clone https://github.com/your-repo/QuizGen-AI.git
# %cd QuizGen-AI
# !pip install torch transformers datasets evaluate sacrebleu rouge-score accelerate sentencepiece pyyaml"""),

    code_cell("""import sys
from pathlib import Path

PROJECT_ROOT = Path("..").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import yaml
from src.question_generation.model_loader import get_device, load_qg_model
from src.question_generation.train import QuestionGenerationTrainer, TrainingConfig
from src.question_generation.data_preparation import QuestionDataPreparator

print("PyTorch Version:", torch.__version__)
print("CUDA Available: ", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU Device:     ", torch.cuda.get_device_name(0))
    print("VRAM (GB):      ", round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2))"""),

    md_cell("""### 1. Training Architecture & Loss Formulation
- **Model**: T5-small (Encoder-Decoder Transformer, 6 encoder layers, 6 decoder layers, 8 attention heads, 512 embedding dim).
- **Objective**: Maximum Likelihood Estimation (MLE) / Sequence Cross-Entropy Loss:
$$\\mathcal{L}_{\\theta} = - \\sum_{t=1}^{|Y|} \\log P_{\\theta}(y_t \\mid y_{<t}, X)$$
where $X$ is the prompt context + answer, and $Y$ is the target question sequence."""),

    code_cell("""# Load training configuration
config_path = PROJECT_ROOT / "configs" / "training_config.yaml"
config = TrainingConfig.from_yaml(config_path)

print("Model:       ", config.model_name_or_path)
print("Batch size:  ", config.train_batch_size)
print("Learning rate:", config.learning_rate)
print("Epochs:      ", config.num_train_epochs)
print("Output dir:  ", config.output_dir)"""),

    md_cell("""### 2. Loading Prepared Splits
We load the prepared 10,480 training and 887 validation records."""),

    code_cell("""preparator = QuestionDataPreparator()
train_data = preparator.load_prepared_split("train", as_dataset=False)
val_data = preparator.load_prepared_split("validation", as_dataset=False)

print(f"Loaded {len(train_data):,} training examples.")
print(f"Loaded {len(val_data):,} validation examples.")"""),

    md_cell("""### 3. Executing Training
The trainer automatically:
- Manages dynamic batch padding via DataLoader to prevent GPU OOM
- Applies AdamW with linear warmup
- Supports mixed precision FP16 on CUDA
- Saves checkpoints whenever validation loss improves"""),

    code_cell("""trainer = QuestionGenerationTrainer(config=config)
history = trainer.train()

print("Best Validation Loss:", history.get("best_val_loss"))
print("Best Epoch:          ", history.get("best_epoch"))
print("Total Time (seconds):", history.get("training_time_seconds"))"""),

    md_cell("""### 4. Visualizing Loss Curves
We plot the training loss vs validation loss across optimization steps."""),

    code_cell("""import matplotlib.pyplot as plt

if "epochs" in history and len(history["epochs"]) > 0:
    epochs = [e["epoch"] for e in history["epochs"]]
    train_losses = [e["train_loss"] for e in history["epochs"]]
    val_losses = [e["val_loss"] for e in history["epochs"]]

    plt.figure(figsize=(8, 4))
    plt.plot(epochs, train_losses, marker='o', label="Train Loss", color="royalblue")
    plt.plot(epochs, val_losses, marker='s', label="Validation Loss", color="crimson")
    plt.xlabel("Epoch")
    plt.ylabel("Cross-Entropy Loss")
    plt.title("T5 Question Generation Training & Validation Loss")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.legend()
    plt.tight_layout()
    plt.show()"""),

    md_cell("""### 5. Quick Test of Saved Checkpoint
Let's verify generation on a novel context-answer pair."""),

    code_cell("""from src.question_generation.inference import QuestionGenerator

generator = QuestionGenerator(model_path=config.output_dir)
result = generator.generate(
    context="Mitochondria are membrane-bound cell organelles that generate most of the chemical energy needed to power the cell's biochemical reactions.",
    answer="Mitochondria"
)

print("Generated Question:", result.generated_question)
print("Status:            ", result.status)
print("Metadata:          ", result.metadata)""")
]

# ==========================================
# 3. 06_question_generation_evaluation.ipynb
# ==========================================
nb6_cells = [
    md_cell("""# QuizGen AI - Phase 2: Notebook 06
## Question Generation Evaluation, Benchmarking & Limitations Analysis

### Overview
This notebook evaluates our fine-tuned T5 model on the held-out **SciQ test split** (884 records).

### Topics Covered:
1. **Quantitative Evaluation**: Computing SacreBLEU, ROUGE-1, ROUGE-2, ROUGE-L, and Exact Match.
2. **Qualitative Inspection**: Verifying grammatical validity, interrogative starters, and context relevance.
3. **Critical Viva Analysis**: Explaining why BLEU and ROUGE alone do NOT reflect genuine question generation quality.
4. **End-to-End Integration**: Connecting Phase 1 NLP pipeline output directly to Phase 2 question generation."""),

    code_cell("""import sys
from pathlib import Path

PROJECT_ROOT = Path("..").resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import pandas as pd
from src.question_generation.evaluate import QuestionGenerationEvaluator
from src.question_generation.integration import Phase1Phase2Integrator

print("Evaluation modules imported successfully.")"""),

    md_cell("""### 1. Running Benchmark Evaluation on Test Split
We benchmark the model against reference questions authored by human contributors in SciQ."""),

    code_cell("""evaluator = QuestionGenerationEvaluator()
# For demonstration in notebook, evaluating on 25 test samples (use None for all 884)
result, records = evaluator.evaluate_test_split(max_samples=25, num_beams=4)

print("--- Quantitative Benchmark Results ---")
print(f"BLEU (SacreBLEU):        {result.bleu_score}")
print(f"ROUGE-1:                 {result.rouge_1}%")
print(f"ROUGE-2:                 {result.rouge_2}%")
print(f"ROUGE-L:                 {result.rouge_l}%")
print(f"Exact Match:             {result.exact_match}%")
print(f"Grammatical Validity:    {result.grammatical_validity_pct}%")
print(f"Context Relevance:       {result.context_relevance_pct}%")"""),

    md_cell("""### 2. Inspecting Sample Predictions Side-by-Side
Let's inspect how the model's generated questions compare to human reference questions."""),

    code_cell("""records_df = pd.DataFrame(records)[["context", "answer", "reference_question", "generated_question", "exact_match"]]
records_df.head(5)"""),

    md_cell("""### 3. Critical Viva Defense: Limitations of BLEU & ROUGE
Why are BLEU and ROUGE insufficient to assess question generation?
1. **Paraphrase Blindness**:
   If reference is *"What is the power house of the cell?"* and model generates *"Which organelle produces cellular ATP?"*, BLEU score is near **0.0** despite the generated question being scientifically accurate and sophisticated.
2. **Reference Diversity**:
   SciQ has only one reference question per context. Standard machine translation uses 4+ references to achieve representative BLEU scores.
3. **True Metric of Quality**:
   The primary standard for an educational MCQ question is:
   - Is it grammatically well-formed?
   - Is it answerable exclusively from the passage?
   - Does it uniquely test the intended target answer?"""),

    md_cell("""### 4. End-to-End Integration with Phase 1 Pipeline
Here we test the complete workflow:
1. Ingest educational text.
2. Run Phase 1 (extraction, cleaning, POS/NER, sentence extraction, keyword ranking).
3. Pass Phase 1 outputs to Phase 2.
4. Generate structured question outputs."""),

    code_cell("""sample_text = (
    "Supervised learning is an approach to creating artificial intelligence, where a computer algorithm is trained on input data that has been labeled for a particular output. "
    "The model can then classify new unseen data by learning patterns from the labeled training examples. "
    "Common supervised learning algorithms include support vector machines, decision trees, and linear regression."
)

integrator = Phase1Phase2Integrator()
from src.pipeline import QuizGenNLPPipeline

nlp_pipeline = QuizGenNLPPipeline()
phase1_out = nlp_pipeline.process_raw_text(sample_text, document_name="AI_Lecture.txt")

# Pass Phase 1 outputs into Phase 2
phase2_out = integrator.generate_from_phase1_output(phase1_out)

print(f"Document: {phase2_out['document_name']}")
print(f"Questions Generated: {phase2_out['total_questions_generated']}")
print(json.dumps(phase2_out['questions'], indent=2))"""),

    md_cell("""### Phase 2 Complete
Phase 2 provides verified, modular, and integrated question generation.
In Phase 3, these questions and answers will be passed to the Distractor Generation module to form complete 4-option multiple-choice quizzes.""")
]

# Write notebooks to disk
def save_nb(cells, filename):
    out_file = notebooks_dir / filename
    nb_dict = {
        "cells": cells,
        "metadata": {
            "language_info": {"name": "python", "version": "3.11"},
            "colab": {"name": Path(filename).stem, "provenance": []},
            "accelerator": "GPU"
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(nb_dict, f, indent=2)
    print(f"Saved notebook: {out_file} ({len(cells)} cells)")

save_nb(nb4_cells, "04_question_generation_data.ipynb")
save_nb(nb5_cells, "05_t5_fine_tuning.ipynb")
save_nb(nb6_cells, "06_question_generation_evaluation.ipynb")
print("All 3 notebooks successfully written!")
