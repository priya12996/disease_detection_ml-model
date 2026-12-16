# Hugging Face Spaces (Docker SDK) image for the real-model backend.
# HF free CPU Spaces give far more RAM than Render's free 512 MB, which is
# why this is the recommended free host for TensorFlow inference.
# The Space repo must contain: Dockerfile, main.py, labels.json,
# requirements.txt, best_model.h5, and SPACE_README.md renamed to README.md.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TF_CPP_MIN_LOG_LEVEL=2 \
    PORT=7860 \
    MODEL_PATH=best_model.h5 \
    LABELS_PATH=labels.json \
    DEMO_MODE=0 \
    TRUST_PROXY=1 \
    RATE_LIMIT_PER_MINUTE=30 \
    MAX_UPLOAD_MB=10
# CORS_ORIGINS: set in the Space settings to the Vercel origin, e.g.
# https://disease-detection-ml-model.vercel.app
# (unset = *.vercel.app + localhost regex, which already covers it)

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY main.py labels.json best_model.h5 ./

# HF Spaces run containers as uid 1000.
RUN useradd -m -u 1000 appuser && chown -R appuser /app
USER appuser

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
  CMD python -c "import urllib.request,os; urllib.request.urlopen('http://127.0.0.1:'+os.environ.get('PORT','7860')+'/health', timeout=8)" || exit 1

CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-7860}"]
