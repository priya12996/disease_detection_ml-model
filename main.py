"""Plant leaf disease detection API (FastAPI).

Fixes the old stub, which fed a (1, 3) float vector into an image CNN that
expects (1, 224, 224, 3) and crashed with a shape error.

Model: best_model.h5 (MobileNetV2 transfer learning, 15 PlantVillage classes:
bell pepper / potato / tomato), already committed in this repo root.
Preprocessing matches train_model.py exactly: resize 224x224, rescale 1/255.
(Note: NOT MobileNetV2 preprocess_input — training used rescale=1./255 only.)

Class order comes from labels.json (single source of truth, shared with the
frontend). Derivation/uncertainty is documented inside labels.json: training
used flow_from_directory('dataset/train') => alphabetical folder order, and
dataset/train has exactly the 15 folders in labels.json. The old labels.txt
had 17 lines (extra 'Healthy' + 'PlantVillage'), shifting labels. Because the
.h5 output width could not be inspected in the upgrade environment, inference
checks the output width: 15 -> labels.json classes, 17 -> legacy 17-line
order, anything else -> explicit error instead of silently wrong labels.

If TensorFlow or the model file is unavailable (or DEMO_MODE=1), /predict
returns a clearly flagged demo response ({"demo": true, ...}) with
deterministic sample predictions derived from the image bytes, so the UI can
be demoed without pretending to run the real model.

Env vars (see .env.example):
  MODEL_PATH       default: best_model.h5 (repo root, next to this file)
  LABELS_PATH      default: labels.json
  CORS_ORIGINS     comma-separated origins, e.g.
                   https://your-app.vercel.app,http://localhost:8000
                   If unset, allows *.vercel.app + localhost via regex.
  DEMO_MODE        "1" forces demo responses even if the model loads.
  MAX_UPLOAD_MB    default 10
"""

import hashlib
import io
import json
import os
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = Path(os.getenv("MODEL_PATH", BASE_DIR / "best_model.h5"))
LABELS_PATH = Path(os.getenv("LABELS_PATH", BASE_DIR / "labels.json"))
DEMO_MODE = os.getenv("DEMO_MODE", "").strip() in ("1", "true", "True")
MAX_UPLOAD_BYTES = int(float(os.getenv("MAX_UPLOAD_MB", "10")) * 1024 * 1024)
IMAGE_SIZE = (224, 224)
TOP_K = 3
LOW_CONFIDENCE = 0.60

with open(LABELS_PATH, encoding="utf-8") as f:
    _LABELS = json.load(f)
CLASSES = _LABELS["classes"]
LEGACY_LABELS_17 = _LABELS.get("legacy_labels_17", [])
assert [c["index"] for c in CLASSES] == list(range(len(CLASSES))), "labels.json indices must be 0..n-1 in order"

app = FastAPI(title="Plant Disease Detection API", version="2.0.0")

_cors = [o.strip() for o in os.getenv("CORS_ORIGINS", "").split(",") if o.strip()]
if _cors:
    app.add_middleware(
        CORSMiddleware, allow_origins=_cors, allow_methods=["GET", "POST"],
        allow_headers=["*"],
    )
else:
    # Default: any Vercel deployment domain + local dev. Set CORS_ORIGINS in
    # production to pin this to your exact frontend origin(s).
    app.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"https://[a-z0-9-]+\.vercel\.app|http://(localhost|127\.0\.0\.1)(:\d+)?",
        allow_methods=["GET", "POST"], allow_headers=["*"],
    )

_model = None
_model_error = None
_model_tried = False


def get_model():
    """Lazy-load TensorFlow + model once. Returns model or None (demo mode)."""
    global _model, _model_error, _model_tried
    if DEMO_MODE:
        _model_error = "DEMO_MODE=1"
        return None
    if _model_tried:
        return _model
    _model_tried = True
    try:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"model file not found: {MODEL_PATH}")
        from tensorflow.keras.models import load_model  # heavy import, lazy

        _model = load_model(str(MODEL_PATH))
    except Exception as exc:  # TF missing, OOM, corrupt file, version skew...
        _model = None
        _model_error = f"{type(exc).__name__}: {exc}"
    return _model


def preprocess_image(data: bytes):
    """Bytes -> float32 array (1, 224, 224, 3) in [0, 1], as in training."""
    import numpy as np
    from PIL import Image, UnidentifiedImageError

    try:
        img = Image.open(io.BytesIO(data)).convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise HTTPException(status_code=422, detail="Uploaded file is not a readable image.") from exc
    img = img.resize(IMAGE_SIZE)
    arr = np.asarray(img, dtype=np.float32) / 255.0  # rescale=1./255 in training
    return np.expand_dims(arr, axis=0)


def labels_for_width(width: int):
    """Map model output width to label list; refuse unknown widths."""
    if width == len(CLASSES):
        return [c["id"] for c in CLASSES]
    if width == len(LEGACY_LABELS_17) and LEGACY_LABELS_17:
        return LEGACY_LABELS_17
    raise HTTPException(
        status_code=500,
        detail=f"Model output width {width} matches neither labels.json "
               f"({len(CLASSES)} classes) nor legacy labels ({len(LEGACY_LABELS_17)}). "
               "Refusing to guess labels.",
    )


def format_top_k(probabilities, label_ids, k=TOP_K):
    """Probabilities + label ids -> top-k list with display info attached."""
    order = sorted(range(len(probabilities)), key=lambda i: probabilities[i], reverse=True)[:k]
    by_id = {c["id"]: c for c in CLASSES}
    results = []
    for i in order:
        label_id = label_ids[i]
        info = by_id.get(label_id, {})
        results.append({
            "index": int(i),
            "label": label_id,
            "crop": info.get("crop"),
            "crop_hi": info.get("crop_hi"),
            "disease": info.get("name"),
            "disease_hi": info.get("name_hi"),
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


def predict_probabilities(data: bytes):
    """Returns (probabilities list, label_ids list, demo bool)."""
    model = get_model()
    if model is None:
        return demo_probabilities(data), [c["id"] for c in CLASSES], True
    batch = preprocess_image(data)
    probs = model.predict(batch, verbose=0)[0]
    probs = [float(p) for p in probs]
    return probs, labels_for_width(len(probs)), False


@app.get("/health")
def health():
    model = get_model()
    return {
        "status": "ok",
        "model_loaded": model is not None,
        "demo_mode": model is None,
        "demo_reason": None if model is not None else _model_error,
        "num_classes": len(CLASSES),
        "model_path": str(MODEL_PATH),
    }


@app.get("/labels")
def labels():
    return {"classes": CLASSES, "derivation": _LABELS.get("derivation"),
            "uncertainty": _LABELS.get("uncertainty")}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Please upload an image file (JPG/PNG).")
    data = await file.read()
    if not data:
        raise HTTPException(status_code=422, detail="Empty upload.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"Image too large (max {MAX_UPLOAD_BYTES // (1024*1024)} MB).")
    # Validate it really is an image even in demo mode.
    preprocess_image(data)
    probabilities, label_ids, demo = predict_probabilities(data)
    top = format_top_k(probabilities, label_ids)
    info = next((c for c in CLASSES if c["id"] == top[0]["label"]), None)
    return {
        "demo": demo,
        "demo_notice": ("Demo mode — sample prediction, not from the trained model. "
                        "Connect the backend with TensorFlow + best_model.h5 for real inference."
                        if demo else None),
        "predictions": top,
        "top_prediction": top[0],
        "low_confidence": top[0]["confidence"] < LOW_CONFIDENCE,
        "retake_hint": ("Confidence is low — retake a close, well-lit photo of a single leaf "
                        "against a plain background." if top[0]["confidence"] < LOW_CONFIDENCE else None),
        "info": ({k: info[k] for k in ("symptoms", "treatment", "prevention")} if info else None),
        "disclaimer": "AI estimate only — not a substitute for expert/agronomist advice. "
                      "Confirm before spraying or destroying plants.",
    }
