# RetainIQ dashboard: one container for Render, Railway, Fly.io, Hugging Face Spaces or any VM.
#   docker build -t retainiq .
#   docker run --rm -p 8501:8501 retainiq        -> http://localhost:8501
FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# Dependencies first, so code changes do not reinstall them (all have prebuilt Linux wheels).
COPY requirements.txt .
RUN pip install -r requirements.txt

# App code, saved models, data and report files the dashboard reads.
COPY . .

# Run as a non-root user.
RUN useradd --create-home appuser && chown -R appuser /app
USER appuser

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD python -c "import os, urllib.request; urllib.request.urlopen(f'http://localhost:{os.environ.get(\"PORT\", 8501)}/_stcore/health')"

# Hosts like Render/Railway/Spaces pass the port in $PORT; default 8501.
# 0.0.0.0 is required inside a container (localhost would be unreachable from outside).
CMD streamlit run app/main.py --server.address=0.0.0.0 --server.port=${PORT:-8501}
