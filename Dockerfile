# API image: serves the baseline sentiment model with FastAPI.
# Used by Render (render.yaml) and for local container runs.
FROM python:3.10.6-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# API-only dependencies (no Streamlit, torch or BERTopic). Installed before
# the code is copied so this layer is cached across code changes.
COPY requirements_api.txt requirements_api.txt
# Upgrading setuptools clears known CVEs in the version bundled with 3.10.6.
RUN pip install --upgrade pip setuptools && pip install -r requirements_api.txt

# Code (filtered by .dockerignore). models/ is copied only if it exists in the
# build context; in production the model is downloaded at startup from
# BASELINE_MODEL_URL instead (see bparadigm/model_store.py).
COPY . .

# Run as an unprivileged user; it owns models/ so a startup download can write.
RUN useradd --create-home --uid 10001 appuser \
 && mkdir -p /app/models/baseline \
 && chown -R appuser /app/models
USER appuser

EXPOSE 8000
# Render sets PORT (default 10000); locally it falls back to 8000.
# One worker fits a 512 MB instance; --proxy-headers because TLS ends at
# the platform's proxy.
CMD ["sh", "-c", "exec uvicorn api.fast:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --proxy-headers --forwarded-allow-ips='*' --timeout-keep-alive 30"]
