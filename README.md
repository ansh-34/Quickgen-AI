# QuizGen AI — Hybrid NLP & Fine-Tuned Transformer MCQ Generation Platform

[![CI](https://github.com/ansh-34/Quickgen-AI/actions/workflows/ci.yml/badge.svg)](https://github.com/ansh-34/Quickgen-AI/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](https://pytorch.org/)
[![Hugging Face Models](https://img.shields.io/badge/%F0%9F%A4%97%20Models-para--para%2Fquizgen--ai--models-FFD21E.svg)](https://huggingface.co/para-para/quizgen-ai-models)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![Next.js 15](https://img.shields.io/badge/Frontend-Next.js%2015-000000.svg)](https://nextjs.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**QuizGen AI** is an end-to-end automated Multiple-Choice Question (MCQ) generation system that converts `.pdf`, `.docx`, `.pptx`, `.txt`, and raw text into grounded, validated 4-option quizzes using a **Hybrid RAG + NLP + Fine-Tuned Seq2Seq Transformer** pipeline, served via **FastAPI** and **Next.js**.

---

## Architecture Overview

Rather than relying on closed LLM APIs that can hallucinate answers outside source material, QuizGen AI decouples **topic-targeted Hybrid RAG retrieval**, **extractive answer grounding**, **neural question generation**, **semantic distractor ranking**, and **deterministic validation**:

```mermaid
flowchart LR
    A["PDF / DOCX / PPTX / TXT"] --> B["Document Extractor<br/>(PyMuPDF, python-docx, python-pptx)"]
    B --> R["Hybrid RAG Retriever (Optional Topic)<br/>(Sliding Chunks + BM25 + MiniLM Dense + RRF)"]
    R --> C["Extractive NLP<br/>(spaCy, TF-IDF, Noun Phrases & NER)"]
    C --> D["(Context, Grounded Answer)"]
    D --> E["Fine-Tuned Seq2Seq QG<br/>(FLAN-T5-base / T5-base / BART-base / T5-small)"]
    E --> F["Distractor Engine<br/>(all-MiniLM-L6-v2 + WordNet + Rules)"]
    F --> G["Quality & Leakage Validator<br/>(4 Unique Options + Chunk Citations)"]
    G --> H["FastAPI REST API & Next.js Quiz App"]
```

### Key Design Decisions
- **Zero-Hallucination Grounding:** Answers are extracted strictly from source text spans before question generation, guaranteeing every correct option is supported verbatim by the uploaded document.
- **Controlled Multi-Model Study:** Four encoder–decoder models (`FLAN-T5-base`, `T5-base`, `BART-base`, `T5-small`) were fine-tuned on identical SciQ splits with explicit architecture-specific learning-rate and precision controls (`bf16` for FLAN-T5, `fp16` for T5/BART).
- **Deterministic Post-Processing & Quality Gates:** Built-in rules fix declarative generations, normalize WH-words, and block answer leakage, insufficient distractors, or malformed options instead of fabricating low-quality choices.
- **Offline-First Serving:** Checkpoints load lazily on demand with `local_files_only=True`, single-model memory bounding, and isolated temporary upload cleanup.

---

## 4-Model Comparative Study & Results

All trained `best_model` checkpoints are hosted on Hugging Face Hub at [`para-para/quizgen-ai-models`](https://huggingface.co/para-para/quizgen-ai-models).

### 1. Stage-3 Fine-Tuning Dynamics (`2× NVIDIA Tesla T4`, `10,480` Train / `887` Val)

| Model | Params | LR & Precision | Best Val Loss (Ckpt) | Epoch 4 Val Loss | GPU Time | Peak VRAM |
|---|---:|---|---:|---:|---:|---:|
| **FLAN-T5-base** *(Default)* | `247.6M` | `1e-4`, `bf16` | **`1.5276` (Ep 2)** | `1.5346` *(+0.007)* | `52.3 min` | `12.07 GB` |
| **T5-base** | `222.9M` | `3e-4`, `fp16` | `1.5451` (Ep 2) | `1.6422` *(+0.097)* | `48.4 min` | `9.94 GB` |
| **BART-base (Rerun)** | `139.4M` | `3e-5`, `fp16` | `1.7670` (Ep 4) | `1.7670` *(converging)* | **`22.7 min`** | **`4.85 GB`** |
| **T5-small** *(Baseline)* | `60.5M` | `3e-4`, `fp16` | Kaggle baseline | Kaggle baseline | — | — |

![SciQ Validation Loss Across Epochs](docs/images/validation_loss_curves.png)

> **Key Finding:** `FLAN-T5-base` achieved both the lowest validation loss (`1.5276`) and strong regularization through Epoch 4 (`1.5346`), whereas `T5-base` began overfitting after Epoch 2 (`1.5451 → 1.6422`). `BART-base` trained in half the time and under `5 GB` VRAM while improving monotonically through Epoch 4.

### 2. Held-Out Question Generation & End-to-End MCQ Benchmark (`outputs/model_comparison/comparison_report.md`)

Evaluated under an identical prompt (`generate question: context: {context} answer: {answer}`), shared decoding (`num_beams=4`, `no_repeat_ngram_size=2`, `max_new_tokens=64`), held-out SciQ test slices (`n=24`), and end-to-end PDF/DOCX documents (`10` candidate MCQs per model):

| Model | BLEU | ROUGE-1 | ROUGE-2 | ROUGE-L | Exact Match | Gram. Valid | Answer Leak | CPU Latency | E2E MCQ Accepted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **FLAN-T5-base** *(Default)* | **`39.09`** | `66.68` | **`51.48`** | **`61.83`** | **`16.67%`** | **`95.83%`** | **`0.00%`** | `5.58s/q` | **`9 / 10 (90%)`** |
| **BART-base (Rerun)** | `38.94` | **`68.33`** | `51.36` | `61.45` | `12.50%` | **`95.83%`** | **`0.00%`** | `4.36s/q` | **`9 / 10 (90%)`** |
| **T5-base** | `38.34` | `65.79` | `49.68` | `61.30` | `12.50%` | **`95.83%`** | `4.17%` | `5.48s/q` | **`9 / 10 (90%)`** |
| **T5-small** *(Baseline)* | `36.02` | `63.49` | `45.93` | `59.07` | `12.50%` | `91.67%` | `4.17%` | **`0.92s/q`** | **`9 / 10 (90%)`** |

![4-Model QG and Latency Comparison](docs/images/model_comparison_metrics.png)

- **Baseline Full-Test Reference (`T5-small`, `n=884` SciQ test rows):** `BLEU 43.33`, `ROUGE-1 67.81`, `ROUGE-2 50.66`, `ROUGE-L 61.82`, `Exact Match 13.12%`, `Grammatical Validity 96.04%`, `Context Relevance 99.89%`, `Answer Leakage 2.49%` ([`outputs/evaluation/evaluation_metrics.json`](outputs/evaluation/evaluation_metrics.json)).
- **Post-Processing Impact:** On `T5-small`, rule-based WH-normalization and cleanup improved raw-to-processed BLEU (`35.62 → 36.02`), ROUGE-L (`58.55 → 59.07`), and Exact Match (`8.33% → 12.50%`). Full per-model tables are in [`outputs/model_comparison/comparison_report.md`](outputs/model_comparison/comparison_report.md).

### 3. Hybrid RAG Retrieval Evaluation (`outputs/rag_evaluation/rag_benchmark.json`)

When a user supplies a `topic_query` (and optional `document_ids` across multiple files), [`HybridRetriever`](src/rag/retriever.py) chunks text via sentence-aware sliding windows (`160` words, `40`-word overlap) and ranks passages via **Okapi BM25**, **L2-normalized `all-MiniLM-L6-v2` Dense Vectors**, or **Reciprocal Rank Fusion (`k=60`)**, attaching chunk provenance (`source_document`, `source_chunk_id`, `retrieval_score`) to each graded MCQ.

Benchmarked over `18` multi-domain study chunks and `20` topic, acronym, and zero-overlap paraphrase queries:

| Retrieval Mode | Recall@1 | Recall@3 | MRR@5 | Mean Query Latency |
|---|---:|---:|---:|---:|
| **BM25 (Sparse Lexical)** | `85.0%` | `90.0%` | `0.8767` | **`0.07 ms`** |
| **MiniLM (Dense Semantic)** | **`90.0%`** | **`100.0%`** | **`0.9417`** | `13.76 ms` |
| **Hybrid (BM25 + Dense RRF)** | **`90.0%`** | `95.0%` | `0.9375` | `13.14 ms` |

![Hybrid RAG Retrieval Benchmark](docs/images/rag_retrieval_benchmark.png)

### 4. CPU Dynamic INT8 Quantization Tradeoff (`FLAN-T5-base`, `n=8`)

Evaluated `torch.ao.quantization.quantize_dynamic` (`torch.nn.Linear` → `qint8`) via `QUIZGEN_CPU_INT8_QUANTIZATION`:

| Variant | Serialized `state_dict` Size | CPU Inference (`ms/sample`) | ROUGE-L | Takeaway |
|---|---:|---:|---:|---|
| **FP32** *(Default)* | `944.55 MB` | `3,648.38 ms` | `74.19` | Slightly faster per-step decoding without dequant overhead |
| **Dynamic INT8** | **`307.13 MB (-67.48%)`** | `3,721.75 ms (0.98×)` | `72.84 (-1.35)` | Cuts memory footprint by two-thirds for tight-RAM hosts |

---

## Dataset Integrity & Exploratory Analysis

- **Source:** AllenAI SciQ (`dataset/processed/question_generation/`) — **`10,480` train / `887` validation / `884` held-out test** (`0` empty fields, `0` cross-split `(context, answer, question)` triplet overlap; `878`-row zero-question-overlap sensitivity subset also tracked).

![SciQ Dataset Exploratory Analysis](docs/images/sciq_dataset_analysis.png)

---

## Repository Layout

```text
QuizGen-AI/
├── src/
│   ├── document_processing/   # Multi-format PDF/DOCX/PPTX/TXT extractors
│   ├── nlp/                   # Cleaning, POS, NER, TF-IDF, sentence & question quality rules
│   ├── rag/                   # Sliding-window chunker, Okapi BM25 + MiniLM dense + RRF retriever
│   ├── question_generation/   # Prompting, batched decoding, WH-normalization, regeneration
│   ├── mcq_generation/        # Answer extractor, MiniLM/WordNet distractors, difficulty, validator
│   └── model_comparison/      # Leakage auditor, 4-model inference, QG/MCQ eval, reporting
├── backend/
│   ├── app/                   # FastAPI v1 routes, lazy model service, TTL stores, security checks
│   ├── Dockerfile             # Reproducible CPU Python 3.11 FastAPI container
│   └── tests/                 # API & live checkpoint integration tests
├── frontend/
│   ├── src/                   # Next.js 15 + React 19 + TypeScript + Tailwind + shadcn/ui
│   └── Dockerfile             # Multi-stage Node 20 Next.js build
├── experiments/training/      # Stage-3 training script & YAML configs (2x T4)
├── outputs/                   # EDA charts, evaluation reports, and comparison JSON/MD
├── docs/images/               # Publication-ready training and benchmark figures
├── tests/                     # 125 unit & pipeline tests
├── .github/workflows/ci.yml   # GitHub Actions CI (unit tests, typecheck, Vitest, Next build)
└── docker-compose.yml         # Multi-service backend + frontend orchestration
```

---

## Quickstart

### 1. Download Trained Model Checkpoints
Local checkpoints are loaded from `models/` (gitignored due to size). Pull all 4 checkpoints from Hugging Face Hub:

```bash
pip install huggingface_hub
python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='para-para/quizgen-ai-models', local_dir='models')"
```

### 2. Run Locally (Backend + Frontend)

**Backend (FastAPI on `:8000`):**
```bash
python -m pip install -r backend/requirements.txt
python -m spacy download en_core_web_sm
python -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload --reload-dir backend --reload-dir src
```

**Frontend (Next.js on `:3000`):**
```bash
cd frontend
npm install
# Copy .env.example -> .env.local (sets NEXT_PUBLIC_API_BASE_URL=http://localhost:8000/api/v1)
npm run dev
```
Open `http://localhost:3000` (interactive API docs at `http://localhost:8000/docs`).

### 3. Run with Docker Compose
```bash
docker compose up --build
```

---

## API Overview (`/api/v1`)

| Method & Endpoint | Purpose |
|---|---|
| `GET /api/v1/health` | Service status, active compute device (`cpu`/`cuda`), available & loaded model state |
| `GET /api/v1/models` | List registered Seq2Seq checkpoints (`flan-t5-base`, `t5-base`, `t5-small`, `bart-base`) |
| `POST /api/v1/documents/upload` | Validate & extract `.pdf`, `.docx`, `.pptx`, or `.txt` files |
| `POST /api/v1/generate` | Generate validated 4-option MCQs from `document_id`/`document_ids` or `raw_text`, with optional `topic_query` + `retrieval_mode` (`hybrid`/`dense`/`bm25`) |
| `GET /api/v1/quizzes/{quiz_id}` | Fetch active quiz questions without revealing answers |
| `POST /api/v1/quizzes/{quiz_id}/submit` | Grade submitted responses and reveal answers, explanations, and RAG chunk citations |

---

## Testing & Verification

GitHub Actions (`.github/workflows/ci.yml`) runs checkpoint-independent Python unit/pipeline tests plus frontend typecheck, Vitest, and Next.js production build. When local checkpoints are present under `models/`, run the full suites:

```bash
# Full Python NLP + Model Comparison + FastAPI integration suites
pytest -v

# Frontend TypeScript check, unit tests, and production build
cd frontend
npx tsc --noEmit
npm test
npm run build
```

---

## License

Released under the [MIT License](LICENSE).
