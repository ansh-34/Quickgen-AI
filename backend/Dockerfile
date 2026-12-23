FROM python:3.11-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/hf_cache \
    NLTK_DATA=/app/nltk_data \
    QUIZGEN_ENV=production \
    QUIZGEN_MODELS_DIR=/app/models \
    QUIZGEN_DEFAULT_MODEL=flan-t5-base \
    QUIZGEN_DEFAULT_NUM_BEAMS=2 \
    QUIZGEN_KEEP_SINGLE_MODEL_LOADED=true \
    QUIZGEN_CORS_ORIGINS=http://localhost:3000,http://127.0.0.1:3000

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /app/requirements.txt
COPY backend/requirements.txt /app/backend/requirements.txt

RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r /app/backend/requirements.txt

RUN python -m spacy download en_core_web_sm \
    && mkdir -p /app/nltk_data /app/hf_cache /app/models \
    && python -c "import nltk; [nltk.download(p, download_dir='/app/nltk_data') for p in ('punkt', 'punkt_tab', 'stopwords', 'wordnet', 'omw-1.4', 'averaged_perceptron_tagger', 'averaged_perceptron_tagger_eng')]"

COPY src /app/src
COPY backend /app/backend

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/api/v1/health').read()"

# Single worker preserves in-memory document & quiz stores
CMD ["python", "-m", "uvicorn", "backend.app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
