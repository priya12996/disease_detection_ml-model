// No backend configuration is needed anymore.
//
// The trained MobileNetV2 CNN (best_model.h5) was converted to ONNX and now
// runs in the browser via ONNX Runtime Web (see app.js and
// model-v1/manifest.json), so predictions are real model inference with no
// server, no API_BASE_URL and no demo mode.
//
// This file is kept only so older deployments/bookmarks that reference it do
// not break. The optional FastAPI backend (main.py) still exists for API use.
window.API_BASE_URL = "";
