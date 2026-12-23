# QuizGen AI — Comparative Transformer Evaluation Report

- **Generated (UTC):** `2026-12-23T10:15:39.517049+00:00`
- **Status:** Complete (4/4 models)
- **Environment:** Python `3.11.9`, PyTorch `2.15.0+cpu`, Transformers `5.22.1`, CUDA `False`

## 1. Shared Experimental Contract & Documented Hyperparameter Differences
- **Unified Prompt:** `generate question: context: {context} answer: {answer}`
- **Shared Decoding:** `num_beams=4`, `max_input_length=512`, `max_new_tokens=64`, `no_repeat_ngram_size=2`, `length_penalty=1.0`, `do_sample=False`

| Model | Base HF ID | Checkpoint Present | LR | Epochs | Eff. Batch Size | Precision | Documented Differences |
|---|---|---|---:|---:|---:|---|---|
| T5-small (Baseline) | `google-t5/t5-small` | `True` | `0.0003` | 4 | 16 | `fp16` | Pre-existing read-only Kaggle GPU baseline checkpoint (4 epochs, lr=3e-4, batch_size=8, grad_accum=2, warmup_steps=0, fp16=True, seed=42). Exact Kaggle data-filtering provenance beyond training_args.bin is documented as limited. |
| T5-base | `google-t5/t5-base` | `True` | `0.0003` | 4 | 16 | `fp16` | Matches baseline T5-small effective batch size (16), epochs (4), and lr (3e-4); uses warmup_ratio=0.05 for larger 223M parameter stability and bf16/fp16 depending on GPU support. |
| FLAN-T5-base | `google/flan-t5-base` | `True` | `0.0001` | 4 | 16 | `bf16` | Instruction-tuned FLAN-T5-base uses lr=1e-4 (vs 3e-4 for pre-trained T5) to avoid overwriting instruction priors, and prefers bf16 precision because FLAN-T5 activations can overflow fp16 (falls back to fp32/safe mixed precision if bf16 hardware is unavailable). |
| BART-base | `facebook/bart-base` | `True` | `3e-05` | 4 | 16 | `fp16` | BART-base uses standard AdamW transformer lr=3e-5 (vs 3e-4 for T5 relative-bias architecture, which diverges on BART) and Byte-Level BPE special tokens (pad_token_id=1, eos/decoder_start=2) while preserving identical prompt, splits, epochs (4), effective batch size (16), and decoding. |

## 2. Dataset Integrity & Baseline T5-small Provenance
- **Prepared Splits (Read-Only):** `train=10480`, `validation=887`, `test=884`
- **Cross-Split Triplet Overlap:** `False` | **Question Overlap (Distinct Contexts):** `train∩val=11`, `train∩test=6`, `val∩test=0`
- **Baseline Provenance Verified Exact:** `False` — Verified Kaggle GPU training settings via training_args.bin (4 epochs, lr=3e-4, batch_size=8, grad_accum=2, fp16=True, seed=42), but trainer_state.json and an explicit dataset/split manifest are absent from best_model/. Exact row-level match between Kaggle training inputs and train_prepared.json (10,480) vs processed/train.csv (10,417 subset) cannot be cryptographically proven from checkpoint files alone.

## 3. Question Generation Evaluation — Primary Held-Out Test Set (884 rows)
### 3A. Raw Model Output (Before QuizGen Post-Processing)
| Model | Checkpoint Status | Samples | BLEU | ROUGE-1 | ROUGE-2 | ROUGE-L | EM (%) | BERTScore F1 | Gram. Valid (%) | QuizGen Pass (%) | Answer Leak (%) | Latency (ms/sample) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T5-small (Baseline) | evaluated | 24 | 35.62 | 62.97 | 45.34 | 58.55 | 8.33 | N/A | 91.67 | 91.67 | 4.17 | 920.08 |
| T5-base | evaluated | 24 | 38.28 | 65.79 | 49.68 | 61.30 | 12.50 | N/A | 95.83 | 91.67 | 4.17 | 5476.66 |
| FLAN-T5-base | evaluated | 24 | 39.09 | 66.68 | 51.48 | 61.83 | 16.67 | N/A | 95.83 | 87.50 | 0.00 | 5579.27 |
| BART-base | evaluated | 24 | 38.94 | 68.33 | 51.36 | 61.45 | 12.50 | N/A | 95.83 | 87.50 | 0.00 | 4356.45 |

### 3B. Post-Processed Output (After QuizGen Rules & WH-Normalization)
| Model | Checkpoint Status | Samples | BLEU | ROUGE-1 | ROUGE-2 | ROUGE-L | EM (%) | BERTScore F1 | Gram. Valid (%) | QuizGen Pass (%) | Answer Leak (%) | Latency (ms/sample) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T5-small (Baseline) | evaluated | 24 | 36.02 | 63.49 | 45.93 | 59.07 | 12.50 | N/A | 91.67 | 91.67 | 4.17 | 920.08 |
| T5-base | evaluated | 24 | 38.34 | 65.79 | 49.68 | 61.30 | 12.50 | N/A | 95.83 | 91.67 | 4.17 | 5476.66 |
| FLAN-T5-base | evaluated | 24 | 39.09 | 66.68 | 51.48 | 61.83 | 16.67 | N/A | 95.83 | 87.50 | 0.00 | 5579.27 |
| BART-base | evaluated | 24 | 38.94 | 68.33 | 51.36 | 61.45 | 12.50 | N/A | 95.83 | 87.50 | 0.00 | 4356.45 |

## 4. Question Generation Evaluation — Sensitivity Subset (878 rows, Excluding 6 Train-Question Overlaps)
### 4A. Raw Model Output (Sensitivity)
| Model | Checkpoint Status | Samples | BLEU | ROUGE-1 | ROUGE-2 | ROUGE-L | EM (%) | BERTScore F1 | Gram. Valid (%) | QuizGen Pass (%) | Answer Leak (%) | Latency (ms/sample) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T5-small (Baseline) | evaluated | 23 | 33.96 | 61.36 | 42.96 | 56.75 | 4.35 | N/A | 91.30 | 91.30 | 4.35 | 920.08 |
| T5-base | evaluated | 23 | 36.67 | 64.30 | 47.49 | 59.61 | 8.70 | N/A | 95.65 | 91.30 | 4.35 | 5476.66 |
| FLAN-T5-base | evaluated | 23 | 37.53 | 65.23 | 49.37 | 60.17 | 13.04 | N/A | 95.65 | 86.96 | 0.00 | 5579.27 |
| BART-base | evaluated | 23 | 37.52 | 66.96 | 49.25 | 59.78 | 8.70 | N/A | 95.65 | 86.96 | 0.00 | 4356.45 |

### 4B. Post-Processed Output (Sensitivity)
| Model | Checkpoint Status | Samples | BLEU | ROUGE-1 | ROUGE-2 | ROUGE-L | EM (%) | BERTScore F1 | Gram. Valid (%) | QuizGen Pass (%) | Answer Leak (%) | Latency (ms/sample) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T5-small (Baseline) | evaluated | 23 | 34.38 | 61.90 | 43.58 | 57.29 | 8.70 | N/A | 91.30 | 91.30 | 4.35 | 920.08 |
| T5-base | evaluated | 23 | 36.73 | 64.30 | 47.49 | 59.61 | 8.70 | N/A | 95.65 | 91.30 | 4.35 | 5476.66 |
| FLAN-T5-base | evaluated | 23 | 37.53 | 65.23 | 49.37 | 60.17 | 13.04 | N/A | 95.65 | 86.96 | 0.00 | 5579.27 |
| BART-base | evaluated | 23 | 37.52 | 66.96 | 49.25 | 59.78 | 8.70 | N/A | 95.65 | 86.96 | 0.00 | 4356.45 |

## 5. End-to-End Document-to-MCQ Pipeline Evaluation
| Model | Status | Docs | Candidate Qs | Accepted MCQs | Rejected MCQs | Acceptance Rate (%) | 4-Unique Options (%) | 1 Correct Ans (%) | Mean Val Score | Runtime (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| T5-small (Baseline) | evaluated | 2 | 10 | 9 | 1 | 90.00 | 100.00 | 100.00 | 1.00 | 31.69 |
| T5-base | evaluated | 2 | 10 | 9 | 1 | 90.00 | 100.00 | 100.00 | 1.00 | 62.73 |
| FLAN-T5-base | evaluated | 2 | 10 | 9 | 1 | 90.00 | 100.00 | 100.00 | 1.00 | 73.48 |
| BART-base | evaluated | 2 | 10 | 9 | 1 | 90.00 | 100.00 | 100.00 | 1.00 | 69.20 |

## 6. Notes & Limitations
- All candidate models evaluated.
- `bert_score` availability is explicitly reported per metric bundle (`N/A` if not installed locally).
- Existing `models/t5_sciq_finetuned/best_model/` weights and `dataset/processed/` splits remain strictly read-only.
