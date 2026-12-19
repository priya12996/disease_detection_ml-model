"""Backend tests that run WITHOUT TensorFlow (mock predictor + demo mode).

Run:  pip install -r requirements-test.txt
      python -m pytest tests/ -q
Real TensorFlow inference is intentionally not covered here — it needs the
TF install + best_model.h5 (see README verification notes).
"""

import io
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import main  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

client = TestClient(main.app)


def png_bytes(color=(40, 140, 40), size=(300, 200)):
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def test_labels_json_is_15_alphabetical_classes():
    data = json.loads((Path(main.__file__).parent / "labels.json").read_text())
    ids = [c["id"] for c in data["classes"]]
    assert len(ids) == 15
    assert ids == sorted(ids), "flow_from_directory order = alphabetical folder names"
    assert "Healthy" not in ids and "PlantVillage" not in ids
    txt = (Path(main.__file__).parent / "labels.txt").read_text().split()
    assert txt == ids


def test_preprocess_shape_and_range():
    arr = main.preprocess_image(png_bytes())
    assert arr.shape == (1, 224, 224, 3)
    assert arr.dtype.name == "float32"
    assert 0.0 <= float(arr.min()) and float(arr.max()) <= 1.0


def test_preprocess_rejects_non_image():
    with pytest.raises(Exception):
        main.preprocess_image(b"not an image")


def test_top_k_formatting_and_label_mapping():
    probs = [0.01] * 15
    probs[7] = 0.80  # Tomato_Late_blight
    probs[6] = 0.10
    top = main.format_top_k(probs, [c["id"] for c in main.CLASSES])
    assert [t["label"] for t in top] == [
        "Tomato_Late_blight", "Tomato_Early_blight", "Pepper__bell___Bacterial_spot"]
    assert top[0]["disease"] == "Late blight" and top[0]["crop"] == "Tomato"
    assert top[0]["confidence"] == 0.80


def test_labels_for_width_15_17_and_unknown():
    assert len(main.labels_for_width(15)) == 15
    legacy = main.labels_for_width(17)
    assert legacy[0] == "Healthy" and legacy[3] == "PlantVillage"
    with pytest.raises(Exception):
        main.labels_for_width(9)


def test_health_reports_demo_when_no_model():
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["num_classes"] == 15
    # In CI/dev without TF this is demo; with TF+model it may be live.
    assert body["demo_mode"] == (not body["model_loaded"])


def test_predict_demo_fallback_flagged(monkeypatch):
    monkeypatch.setattr(main, "get_model", lambda: None)
    res = client.post("/predict", files={"file": ("leaf.png", png_bytes(), "image/png")})
    assert res.status_code == 200
    body = res.json()
    assert body["demo"] is True and "Demo mode" in body["demo_notice"]
    assert len(body["predictions"]) == 3
    confs = [p["confidence"] for p in body["predictions"]]
    assert confs == sorted(confs, reverse=True)
    assert body["info"]["symptoms"] and body["disclaimer"]


def test_predict_with_mock_model(monkeypatch):
    class FakeModel:
        def predict(self, batch, verbose=0):
            assert batch.shape == (1, 224, 224, 3)
            probs = [0.005] * 15
            probs[14] = 0.93  # Tomato_healthy
            return [probs]

    monkeypatch.setattr(main, "get_model", lambda: FakeModel())
    res = client.post("/predict", files={"file": ("leaf.png", png_bytes(), "image/png")})
    body = res.json()
    assert body["demo"] is False
    assert body["top_prediction"]["label"] == "Tomato_healthy"
    assert body["top_prediction"]["healthy"] is True
    assert body["low_confidence"] is False


def test_predict_rejects_non_image_and_empty():
    res = client.post("/predict", files={"file": ("x.txt", b"hello", "text/plain")})
    assert res.status_code in (415, 422)
    res = client.post("/predict", files={"file": ("x.png", b"", "image/png")})
    assert res.status_code == 422


def test_health_model_status_fields():
    body = client.get("/health").json()
    assert body["expected_output_width"] == 17  # verified in best_model.h5
    assert body["model_file"] == "best_model.h5"
    assert "model_file_present" in body and "rate_limit_per_minute" in body
    assert client.get("/").json()["service"] == "plant-disease-api"


def test_error_json_shape_and_magic_bytes():
    # Renamed text file with an image content-type: magic bytes reject it.
    res = client.post("/predict",
                      files={"file": ("leaf.png", b"hello world", "image/png")})
    assert res.status_code == 415
    body = res.json()
    assert body["error"]["code"] == "unsupported_media_type"
    assert body["error"]["status"] == 415 and body["detail"]
    # Missing file field -> structured validation error, not a stack trace.
    res = client.post("/predict")
    assert res.status_code == 422
    assert res.json()["error"]["code"] == "validation_error"


def test_oversize_upload_413(monkeypatch):
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 100)
    res = client.post("/predict",
                      files={"file": ("leaf.png", png_bytes(), "image/png")})
    assert res.status_code == 413
    assert res.json()["error"]["code"] == "file_too_large"


def test_rate_limit_429(monkeypatch):
    monkeypatch.setattr(main, "RATE_LIMIT_PER_MINUTE", 2)
    main._rate_hits.clear()
    codes = [client.post(
        "/predict",
        files={"file": ("leaf.png", png_bytes(), "image/png")}).status_code
        for _ in range(3)]
    assert codes[:2] == [200, 200] and codes[2] == 429
    main._rate_hits.clear()


def test_predict_with_17_output_mock_model(monkeypatch):
    """Shipped model has 17 outputs; legacy order + extra-class info."""
    class Fake17:
        output_shape = (None, 17)

        def predict(self, batch, verbose=0):
            probs = [0.001] * 17
            probs[3] = 0.90   # PlantVillage (stray training class)
            probs[16] = 0.05  # Tomato_healthy in legacy order
            return [probs]

    monkeypatch.setattr(main, "get_model", lambda: Fake17())
    res = client.post("/predict",
                      files={"file": ("leaf.png", png_bytes(), "image/png")})
    body = res.json()
    assert body["demo"] is False
    assert body["model_output_width"] == 17
    assert body["label_order"] == "legacy_17"
    assert body["top_prediction"]["label"] == "PlantVillage"
    assert body["top_prediction"]["disease"]  # never null in the UI
    assert body["predictions"][1]["label"] == "Tomato_healthy"
    assert "retake" in body["info"]["treatment"]


def test_sniff_image_type():
    assert main.sniff_image_type(png_bytes()) == "image/png"
    assert main.sniff_image_type(b"\xff\xd8\xff\xe0rest") == "image/jpeg"
    assert main.sniff_image_type(b"RIFFxxxxWEBP") == "image/webp"
    assert main.sniff_image_type(b"GIF89a") is None


def test_predict_rejects_too_small_image():
    res = client.post("/predict", files={
        "file": ("tiny.png", png_bytes(size=(16, 16)), "image/png")})
    assert res.status_code == 422
    assert "too small" in res.json()["detail"]
