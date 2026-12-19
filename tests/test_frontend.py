"""Frontend regression checks: English UI, honest demo labelling, upload
validation present. Static checks only (no browser needed)."""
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


def test_demo_labelling_is_clear_english():
    assert "Demo mode" in INDEX
    assert "not" in INDEX and "real" in INDEX and "inference" in INDEX
    assert "not a result from the trained model" in INDEX
    assert "demo sample" in APP_JS  # bundled samples stay labelled


def test_upload_validation_rules_present():
    assert "validateUploadMeta" in APP_JS
    assert "MAX_UPLOAD_BYTES = 10 * 1024 * 1024" in APP_JS
    assert "MIN_IMAGE_DIMENSION = 32" in APP_JS
    assert "MAX_IMAGE_PIXELS" in APP_JS
    assert "createImageBitmap" in APP_JS  # decode check before Analyze
    for ext in (".jpg", ".jpeg", ".png", ".webp"):
        assert ext in APP_JS
