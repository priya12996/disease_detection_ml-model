"""Plant leaf disease detection API (FastAPI).

Model: best_model.h5 (MobileNetV2 transfer learning), committed in the repo
root. Verified 17 Dec 2026 by inspecting the .h5 directly (h5py, no
TensorFlow needed): Keras 2.13.1, input (None, 224, 224, 3), final
Dense(17, softmax), kernel shape (128, 17). So this model was trained with
17 class folders and the legacy 17-line label order applies to it — see
labels.json ("legacy_labels_17"). The 15 folders now in dataset/train are
the same list minus the stray "Healthy" and "PlantVillage" folders that
were present at training time. Inference still checks the output width at
runtime: 17 -> legacy order, 15 -> labels.json classes (in case the model
is ever retrained), anything else -> explicit error, never guessed labels.

Preprocessing matches train_model.py exactly: resize 224x224, rescale 1/255.
(Note: NOT MobileNetV2 preprocess_input — training used rescale=1./255 only.)

If TensorFlow or the model file is unavailable (or DEMO_MODE=1), /predict
returns a clearly flagged demo response ({"demo": true, ...}) with
deterministic sample predictions derived from the image bytes, so the UI can
be demoed without pretending to run the real model.

Env vars (see .env.example):
  MODEL_PATH            default: best_model.h5 (next to this file)
  LABELS_PATH           default: labels.json
  CORS_ORIGINS          comma-separated origins. If unset, allows
                        *.vercel.app + localhost via regex.
  DEMO_MODE             "1"/"true" forces demo responses.
  MAX_UPLOAD_MB         default 10 (clamped 1..25)
  RATE_LIMIT_PER_MINUTE default 30 per client IP on POST /predict (0 = off)
  TRUST_PROXY           "1" = read client IP from X-Forwarded-For (only
                        behind a proxy you trust, e.g. HF Spaces / Render)
"""

import hashlib
import io
import json
import os
import threading
import time
from collections import defaultdict, deque
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", BASE_DIR / "best_model.h5"))
LABELS_PATH = Path(os.getenv("LABELS_PATH", BASE_DIR / "labels.json"))
DEMO_MODE = os.getenv("DEMO_MODE", "").strip().lower() in ("1", "true", "yes")
TRUST_PROXY = os.getenv("TRUST_PROXY", "").strip().lower() in ("1", "true", "yes")
IMAGE_SIZE = (224, 224)
TOP_K = 3
LOW_CONFIDENCE = 0.60
MAX_IMAGE_PIXELS = 25_000_000  # decompression-bomb guard (~5000x5000)
ALLOWED_CONTENT_TYPES = {"image/jpeg", "image/png", "image/webp"}


def _env_float(name, default, lo, hi):
    try:
        return min(hi, max(lo, float(os.getenv(name, default))))
    except (TypeError, ValueError):
        return float(default)


MAX_UPLOAD_BYTES = int(_env_float("MAX_UPLOAD_MB", 10, 1, 25) * 1024 * 1024)
RATE_LIMIT_PER_MINUTE = int(_env_float("RATE_LIMIT_PER_MINUTE", 30, 0, 10000))

with open(LABELS_PATH, encoding="utf-8") as f:
    _LABELS = json.load(f)
CLASSES = _LABELS["classes"]
LEGACY_LABELS_17 = _LABELS.get("legacy_labels_17", [])
assert [c["index"] for c in CLASSES] == list(range(len(CLASSES))), \
    "labels.json indices must be 0..n-1 in order"

# Display info for the two extra classes the shipped 17-output model can
# return. They have no disease card in labels.json; never render nulls.
LEGACY_EXTRA_INFO = {
    "Healthy": {
        "crop": "Leaf", "crop_hi": "पत्ता", "name": "Healthy",
        "name_hi": "स्वस्थ", "healthy": True,
        "symptoms": "Model's generic 'Healthy' class (from training folders).",
        "treatment": "No treatment suggested by this class. Keep monitoring.",
        "prevention": "Regular scouting, balanced fertiliser, good airflow.",
    },
    "PlantVillage": {
        "crop": "Leaf", "crop_hi": "पत्ता",
        "name": "Uncertain (PlantVillage class)",
        "name_hi": "अनिश्चित", "healthy": None,
        "symptoms": "The model picked its stray 'PlantVillage' training class, "
                    "which is not a real diagnosis.",
        "treatment": "Do not act on this result — retake a close, well-lit "
                     "photo of a single leaf and try again.",
        "prevention": "—",
    },
}

app = FastAPI(title="Plant Disease Detection API", version="2.1.0")

_cors = [o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()]
_cors_kwargs = dict(allow_methods=["GET", "POST"],
                    allow_headers=["Content-Type"], allow_credentials=False,
                    expose_headers=["Retry-After"], max_age=3600)
if _cors:
    app.add_middleware(CORSMiddleware, allow_origins=_cors, **_cors_kwargs)
else:
    # Default: any Vercel deployment domain + local dev. Set CORS_ORIGINS in
    # production to pin this to your exact frontend origin(s).
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"https://[a-z0-9-]+\.vercel\.app|http://(localhost|127\.0\.0\.1)(:\d+)?",
        **_cors_kwargs)


@app.middleware("http")
async def security_headers(request, call_next):
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    if request.url.path in ("/predict", "/health"):
        response.headers["Cache-Control"] = "no-store"
    return response


def _error(status, code, message, headers=None):
    return JSONResponse(
        status_code=status,
        content={"error": {"code": code, "message": message, "status": status},
                 "detail": message},
        headers=headers or {},
    )


@app.exception_handler(HTTPException)
async def http_error_handler(request, exc):
    code = {413: "file_too_large", 415: "unsupported_media_type",
            422: "invalid_image", 429: "rate_limited"}.get(
                exc.status_code, "http_error")
    return _error(exc.status_code, code, str(exc.detail),
                  headers=getattr(exc, "headers", None))


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request, exc):
    return _error(422, "validation_error",
                  "Request validation failed — send one image as form field 'file'.")


@app.exception_handler(Exception)
async def unhandled_error_handler(request, exc):
    return _error(500, "internal_error",
                  "Something went wrong on the server. Please try again.")


# --- rate limiting (in-memory sliding window; fine for a single instance) ---
_rate_hits = defaultdict(deque)
_rate_lock = threading.Lock()


def check_rate_limit(request):
    if RATE_LIMIT_PER_MINUTE <= 0:
        return
    if TRUST_PROXY:
        forwarded = request.headers.get("x-forwarded-for", "")
        client = forwarded.split(",")[0].strip() or "unknown"
    else:
        client = request.client.host if request.client else "unknown"
    now = time.monotonic()
    with _rate_lock:
        hits = _rate_hits[client]
        while hits and hits[0] <= now - 60:
            hits.popleft()
        if len(hits) >= RATE_LIMIT_PER_MINUTE:
            retry = max(1, int(60 - (now - hits[0])) + 1)
            raise HTTPException(
                status_code=429,
                detail=f"Too many requests — wait {retry}s and try again.",
                headers={"Retry-After": str(retry)},
            )
        hits.append(now)


_model = None
_model_error = None
_model_tried = False
_model_lock = threading.Lock()
_predict_lock = threading.Lock()


def get_model():
    """Lazy-load TensorFlow + model once. Returns model or None (demo mode)."""
    global _model, _model_error, _model_tried
    if DEMO_MODE:
        _model_error = "DEMO_MODE is on"
        return None
    if _model_tried:
        return _model
    with _model_lock:
        if _model_tried:
            return _model
        _model_tried = True
        try:
            if not MODEL_PATH.exists():
                raise FileNotFoundError(f"model file not found: {MODEL_PATH.name}")
            from tensorflow.keras.models import load_model  # heavy, lazy

            _model = load_model(str(MODEL_PATH))
        except Exception as exc:  # TF missing, OOM, corrupt, version skew...
            _model = None
            _model_error = f"{type(exc).__name__}: {exc}"[:300]
    return _model


def sniff_image_type(data: bytes):
    """Magic-byte check so a renamed non-image never reaches the decoder."""
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    return None


def preprocess_image(data: bytes):
    """Bytes -> float32 array (1, 224, 224, 3) in [0, 1], as in training."""
    import numpy as np
    from PIL import Image, UnidentifiedImageError

    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        img = Image.open(io.BytesIO(data))
        if img.width * img.height > MAX_IMAGE_PIXELS:
            raise HTTPException(
                status_code=422,
                detail="Image is too large in pixels — please resize it first.")
        if img.width < 32 or img.height < 32:
            raise HTTPException(
                status_code=422,
                detail="Image is too small (minimum 32x32 pixels) — "
                       "please upload a clearer, larger leaf photo.")
        img = img.convert("RGB")
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(
            status_code=422,
            detail="Uploaded file is not a readable JPG/PNG/WebP image.") from exc
    img = img.resize(IMAGE_SIZE)
    arr = np.asarray(img, dtype=np.float32) / 255.0  # rescale=1./255 in training
    return np.expand_dims(arr, axis=0)


def labels_for_width(width: int):
    """Map model output width to label list; refuse unknown widths."""
    if width == len(LEGACY_LABELS_17) and LEGACY_LABELS_17:
        return LEGACY_LABELS_17  # shipped best_model.h5: verified 17 outputs
    if width == len(CLASSES):
        return [c["id"] for c in CLASSES]
    raise HTTPException(
        status_code=500,
        detail=f"Model output width {width} matches neither legacy labels "
               f"({len(LEGACY_LABELS_17)}) nor labels.json ({len(CLASSES)}). "
               "Refusing to guess labels.",
    )


def info_for(label_id):
    for c in CLASSES:
        if c["id"] == label_id:
            return c
    return LEGACY_EXTRA_INFO.get(label_id, {})


def format_top_k(probabilities, label_ids, k=TOP_K):
    """Probabilities + label ids -> top-k list with display info attached."""
    order = sorted(range(len(probabilities)),
                   key=lambda i: probabilities[i], reverse=True)[:k]
    results = []
    for i in order:
        label_id = label_ids[i]
        info = info_for(label_id)
        results.append({
            "index": int(i),
            "label": label_id,
            "crop": info.get("crop") or "Leaf",
            "crop_hi": info.get("crop_hi") or "पत्ता",
            "disease": info.get("name") or label_id,
            "disease_hi": info.get("name_hi") or "",
            "healthy": info.get("healthy"),
            "confidence": round(float(probabilities[i]), 4),
        })
    return results


def demo_probabilities(data: bytes):
    """Deterministic sample distribution from image bytes (NOT the model)."""
    digest = hashlib.sha256(data).digest()
    weights = [1 + (b % 7) for b in digest[: len(CLASSES)]]
    top = digest[16] % len(CLASSES)
    weights[top] += 140  # one clear winner, like a confident sample
    total = float(sum(weights))
    return [w / total for w in weights]


def predict_probabilities(data: bytes, batch):
    """Returns (probabilities, label_ids, demo). `batch` is preprocessed."""
    model = get_model()
    if model is None:
        return demo_probabilities(data), [c["id"] for c in CLASSES], True
    with _predict_lock:  # Keras predict is not safe to call concurrently
        probs = model.predict(batch, verbose=0)[0]
    probs = [float(p) for p in probs]
    return probs, labels_for_width(len(probs)), False


@app.get("/")
def root():
    return {"service": "plant-disease-api", "version": app.version,
            "endpoints": ["GET /health", "GET /labels", "POST /predict"],
            "docs": "/docs"}


@app.get("/health")
def health():
    model = get_model()
    output_width = None
    if model is not None:
        try:
            output_width = int(model.output_shape[-1])
        except Exception:
            output_width = None
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "demo_mode": model is None,
        "demo_reason": None if model is not None else _model_error,
        "model_file": MODEL_PATH.name,
        "model_file_present": MODEL_PATH.exists(),
        "model_file_bytes": MODEL_PATH.stat().st_size if MODEL_PATH.exists() else None,
        "model_output_width": output_width,
        "expected_output_width": len(LEGACY_LABELS_17),  # verified in .h5
        "num_classes": len(CLASSES),
        "max_upload_mb": MAX_UPLOAD_BYTES // (1024 * 1024),
        "rate_limit_per_minute": RATE_LIMIT_PER_MINUTE,
    }


@app.get("/labels")
def labels():
    return {"classes": CLASSES, "legacy_labels_17": LEGACY_LABELS_17,
            "derivation": _LABELS.get("derivation"),
            "uncertainty": _LABELS.get("uncertainty")}


@app.post("/predict")
async def predict(request: Request, file: UploadFile = File(...)):
    check_rate_limit(request)
    if file.content_type and file.content_type not in ALLOWED_CONTENT_TYPES:
        raise HTTPException(
            status_code=415,
            detail="Please upload a JPG, PNG or WebP image.")
    # Stream with a hard cap instead of reading an unbounded upload.
    chunks, total = [], 0
    while True:
        chunk = await file.read(1024 * 256)
        if not chunk:
            break
        total += len(chunk)
        if total > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"Image too large (max {MAX_UPLOAD_BYTES // (1024*1024)} MB).")
        chunks.append(chunk)
    data = b"".join(chunks)
    if not data:
        raise HTTPException(status_code=422, detail="Empty upload.")
    if sniff_image_type(data) is None:
        raise HTTPException(
            status_code=415,
            detail="File content is not a JPG, PNG or WebP image.")
    batch = preprocess_image(data)  # validates + preprocesses once
    probabilities, label_ids, demo = predict_probabilities(data, batch)
    top = format_top_k(probabilities, label_ids)
    info = info_for(top[0]["label"])
    low = top[0]["confidence"] < LOW_CONFIDENCE
    return {
        "demo": demo,
        "demo_notice": ("Demo mode — sample prediction, not from the trained model. "
                        "Connect the backend with TensorFlow + best_model.h5 for "
                        "real inference." if demo else None),
        "model_output_width": None if demo else len(probabilities),
        "label_order": ("demo_15" if demo else
                        "legacy_17" if len(label_ids) == len(LEGACY_LABELS_17)
                        else "labels_json_15"),
        "predictions": top,
        "top_prediction": top[0],
        "low_confidence": low,
        "retake_hint": ("Confidence is low — retake a close, well-lit photo of a "
                        "single leaf against a plain background." if low else None),
        "info": ({k: info[k] for k in ("symptoms", "treatment", "prevention")
                  if info.get(k)} or None),
        "disclaimer": "AI estimate only — not a substitute for expert/agronomist "
                      "advice. Confirm before spraying or destroying plants.",
    }
