# Humanizer (Veritas) — full stack: stylometric + ModernBERT detector, extractive
# human-corpus mode, word-choice fallback, optional LLM providers.
# Target: Oracle Cloud Always Free A1 (ARM64, 4 OCPU / 24 GB, Ubuntu 24.04) or any Docker host.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/root/.cache/huggingface

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends curl ca-certificates && \
    rm -rf /var/lib/apt/lists/*

COPY pyproject.toml README.md ./
COPY veritas ./veritas
COPY web ./web
COPY examples ./examples

RUN pip install --upgrade pip && \
    pip install torch --index-url https://download.pytorch.org/whl/cpu && \
    pip install -e . \
        "fastapi>=0.110" "uvicorn[standard]>=0.29" \
        "transformers>=4.48" "sentence-transformers>=3.0" \
        sentencepiece tiktoken scikit-learn joblib nltk

EXPOSE 8000

# Single worker on purpose: the detector keeps one model instance per process.
CMD ["uvicorn", "veritas.api.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
