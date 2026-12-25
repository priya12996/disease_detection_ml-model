"""Frontend regression checks: English UI, real in-browser CNN inference
(no demo prediction path), upload validation, bundled model integrity.
Static checks only (no browser needed)."""
import base64
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INDEX = (ROOT / "index.html").read_text(encoding="utf-8")
APP_JS = (ROOT / "app.js").read_text(encoding="utf-8")

HINGLISH = ["karein", "khaali", "doosri", "patti", "jaagne", "dikhaya",
            "dekhein", "sirf", "bahut der", "pahuncha", "kam hai"]


def test_ui_is_english_no_hinglish_or_devanagari():
    for text in (INDEX, APP_JS):
        assert not re.search(r"[\u0900-\u097F]", text), "Devanagari UI text found"
        lowered = text.lower()
        for word in HINGLISH:
            assert word not in lowered, f"Hinglish UI text found: {word}"


def test_real_cnn_inference_no_demo_prediction_path():
    assert "banner" not in INDEX.lower()  # Priya: no banner on the page
    assert "onnxruntime-web@1.21.0" in INDEX
    assert "InferenceSession.create" in APP_JS
    assert "MODEL_LABELS" in APP_JS
    assert "42" in APP_JS  # 42-class label order
    assert "Supported crops" in INDEX
    # The old demo/sample prediction machinery must stay gone.
    for gone in ("demoPredict", "demo-banner", "showDemo", "sampleKnownLabel",
                 "generated sample", "API_BASE + \"/predict\""):
        assert gone not in APP_JS and gone not in INDEX, gone


def test_preprocessing_matches_training():
    assert "imageSmoothingEnabled = true" in APP_JS  # bilinear resize
    assert "/ 255" in APP_JS  # rescale=1./255, not preprocess_input
    assert "TTA_VIEWS" in APP_JS  # test-time augmentation batch
    assert "[TTA_VIEWS.length, 3, 224, 224]" in APP_JS


def test_upload_validation_rules_present():
    assert "validateUploadMeta" in APP_JS
    assert "MAX_UPLOAD_BYTES = 10 * 1024 * 1024" in APP_JS
    assert "MIN_IMAGE_DIMENSION = 32" in APP_JS
    assert "MAX_IMAGE_PIXELS" in APP_JS
    assert "createImageBitmap" in APP_JS  # decode check before Analyze
    for ext in (".jpg", ".jpeg", ".png", ".webp"):
        assert ext in APP_JS


def test_bundled_onnx_model_chunks_match_manifest():
    manifest = json.loads((ROOT / "model-v3" / "manifest.json").read_text())
    b64 = "".join((ROOT / "model-v3" / name).read_text()
                  for name in manifest["chunks"])
    model = base64.b64decode("".join(b64.split()))
    assert len(model) == manifest["onnx_bytes"]
    assert hashlib.sha256(model).hexdigest() == manifest["onnx_sha256"]
    assert manifest["output"]["shape"] == ["batch", 42]
    assert manifest["metrics"]["test_accuracy"] > 0.85


def test_real_sample_leaves_present_and_labelled():
    samples = json.loads((ROOT / "samples" / "samples.json").read_text())
    labels = json.loads((ROOT / "labels.json").read_text())
    known = {c["id"] for c in labels["classes"]}
    assert len(known) == 42
    assert len(samples) >= 3
    for sample in samples:
        assert sample["true_label"] in known
        raw = base64.b64decode(
            "".join((ROOT / sample["file"]).read_text().split()))
        assert raw[:3] == b"\xff\xd8\xff"  # real JPEG leaf photo
        assert len(raw) == sample["bytes"]


def test_v3_sample_buttons_and_ui_defect_fixes():
    samples = json.loads((ROOT / "samples" / "samples.json").read_text())
    assert [s["name"] for s in samples] == [
        "Apple scab", "Rose black spot",
        "Tomato yellow leaf curl", "Healthy tomato"]
    css = (ROOT / "style.css").read_text(encoding="utf-8")
    # hidden attribute must win over #preview{display:block}
    assert "[hidden]{display:none!important}" in css
    # even sample grid: 2x2 narrow, 4 across wide
    assert "#sample-row{display:grid;grid-template-columns:repeat(2,1fr)" in css
    assert "repeat(4,1fr)" in css
    # stale result cleared on new selection; assets cache-busted
    assert "function clearResult()" in APP_JS
    assert APP_JS.count("clearResult();") >= 2
    assert "ASSET_VERSION" in APP_JS
    assert 'samples/samples.json?" + ASSET_VERSION' in APP_JS
    vercel = json.loads((ROOT / "vercel.json").read_text())
    by_source = {h["source"]: h["headers"][0]["value"]
                 for h in vercel["headers"]}
    assert "immutable" not in by_source["/samples/(.*)"]
    assert "immutable" in by_source["/model-v3/(.*)"]
