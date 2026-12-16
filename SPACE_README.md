---
title: Plant Disease Detection API
emoji: 🌿
colorFrom: green
colorTo: yellow
sdk: docker
app_port: 7860
pinned: false
---

# Plant Disease Detection API

FastAPI backend serving the trained MobileNetV2 model (`best_model.h5`,
17 output classes — legacy label order, see `labels.json` in the GitHub
repo) for the frontend at
https://disease-detection-ml-model.vercel.app

- `GET /health` — model status (`model_loaded`, `model_output_width`)
- `GET /labels` — class list
- `POST /predict` — multipart form field `file` (JPG/PNG/WebP, max 10 MB)

Source: https://github.com/priya12996/disease_detection_ml-model
