# QuizGen AI — FastAPI Backend

Modular FastAPI backend wrapping the existing Phase 1 (extraction + NLP), Phase 2 (lazy Transformer QG), and Phase 3 (distractors + MCQ validation) pipelines.

## Trained Model Checkpoints

All checkpoints are loaded strictly from local directories (`local_files_only=True`) and lazily on demand (at most one active Seq2Seq model in memory by default):

| Model ID | Display Name | Default | Checkpoint Directory |
|---|---|---|---|
| `flan-t5-base` | FLAN-T5-base | Yes | `models/flan_t5_base_sciq/best_model` |
| `t5-base` | T5-base | No | `models/t5_base_sciq/best_model` |
| `t5-small` | T5-small | No | `models/t5_sciq_finetuned/best_model` |
| `bart-base` | BART-base | No | `models/bart_base_sciq_rerun/best_model` |

## Windows PowerShell Setup & Run

```powershell
# From QuizGen-AI repository root
python -m pip install -r backend\requirements.txt

# Start FastAPI backend on port 8000 (watch backend and src only)
python -m uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload --reload-dir backend --reload-dir src
```

API docs are available at `http://localhost:8000/docs`.

## Environment Variables (`backend/.env.example`)

- `QUIZGEN_ENV` (`development`)
- `QUIZGEN_DEFAULT_MODEL` (`flan-t5-base`)
- `QUIZGEN_MAX_UPLOAD_SIZE_MB` (`15`)
- `QUIZGEN_GENERATION_TIMEOUT_SECONDS` (`180`)
- `QUIZGEN_MAX_QUESTIONS_LIMIT` (`25`)
- `QUIZGEN_KEEP_SINGLE_MODEL_LOADED` (`true`)
- `QUIZGEN_CORS_ORIGINS` (`http://localhost:3000,http://127.0.0.1:3000`)

## API Endpoints (`/api/v1`)

- `GET /api/v1/health` — Application status, device availability (`cpu`/`cuda`), available & loaded model info.
- `GET /api/v1/models` — List all 4 trained models and availability.
- `GET /api/v1/models/{model_id}/status` — Availability and runtime load state for a single model.
- `POST /api/v1/documents/upload` — Multipart upload (`.pdf`, `.docx`, `.pptx`, `.txt`), validation, extraction stats, automatic temp file cleanup.
- `POST /api/v1/generate` — Chunked NLP selection, lazy Transformer question generation, 3 semantic distractors, strict 4-option validation.
- `GET /api/v1/quizzes/{quiz_id}` — Public quiz payload (never reveals correct answers or explanations).
- `POST /api/v1/quizzes/{quiz_id}/submit` — Server-side grading, score/percentage calculation, correct answers, and explanations.
- `GET /api/v1/quizzes/{quiz_id}/results` — Retrieve graded results after submission.

## Running Backend Tests

```powershell
pytest -v backend\tests
```
