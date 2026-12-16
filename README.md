# Plant Disease Detection — पौधों की बीमारी पहचान

Upload a **bell pepper / potato / tomato** leaf photo and get the top-3 most
likely conditions (disease or healthy) with confidence, symptoms, treatment
and prevention guidance in English + Hindi headings.

**Live demo:** 🟢 [disease-detection-ml-model.vercel.app](https://disease-detection-ml-model.vercel.app) _(demo mode)_
**API:** _real model backend pending — see below_

> **Demo mode:** until the backend is deployed and `API_BASE_URL` is set in
> `config.js`, the frontend runs in a clearly-labelled demo mode with sample
> predictions. It never pretends demo output came from the trained model.

## Architecture

```
Browser (static frontend, Vercel)
  index.html / style.css / app.js / config.js
  labels.json  <-- single source of truth for class order + disease info
        |  POST /predict (multipart image)
        v
FastAPI backend (Render)  main.py
  resize 224x224 -> /255 -> best_model.h5 (MobileNetV2) -> top-3 JSON
  GET /health, GET /labels, env-driven CORS, flagged demo fallback
```

- **Model:** Keras MobileNetV2 transfer learning (`train_model.py`):
  ImageNet weights, last 30 layers fine-tuned, GAP → Dense(128) → Dropout(0.3)
  → softmax over 15 classes. Trained on a PlantVillage subset
  (pepper 2 + potato 3 + tomato 10 classes), augmentation + `rescale=1/255`.
- **Accuracy: unknown.** No validation accuracy / confusion matrix was
  recorded during training, and none is claimed here. Evaluate on
  `dataset/val` before quoting any number.
- **Preprocessing contract:** 224×224 resize, pixels ÷ 255 — exactly as in
  training (`rescale=1./255`). Not MobileNetV2 `preprocess_input`.

## Classes (index = model output index)

| # | Class id | Crop | Condition |
|---|----------|------|-----------|
| 0 | Pepper__bell___Bacterial_spot | Bell pepper | Bacterial spot |
| 1 | Pepper__bell___healthy | Bell pepper | Healthy |
| 2 | Potato___Early_blight | Potato | Early blight |
| 3 | Potato___Late_blight | Potato | Late blight |
| 4 | Potato___healthy | Potato | Healthy |
| 5 | Tomato_Bacterial_spot | Tomato | Bacterial spot |
| 6 | Tomato_Early_blight | Tomato | Early blight |
| 7 | Tomato_Late_blight | Tomato | Late blight |
| 8 | Tomato_Leaf_Mold | Tomato | Leaf mold |
| 9 | Tomato_Septoria_leaf_spot | Tomato | Septoria leaf spot |
| 10 | Tomato_Spider_mites_Two_spotted_spider_mite | Tomato | Two-spotted spider mite |
| 11 | Tomato__Target_Spot | Tomato | Target spot |
| 12 | Tomato__Tomato_YellowLeaf__Curl_Virus | Tomato | Yellow leaf curl virus |
| 13 | Tomato__Tomato_mosaic_virus | Tomato | Mosaic virus |
| 14 | Tomato_healthy | Tomato | Healthy |

### Label-order derivation (the bug that was fixed)

`train_model.py` uses `flow_from_directory('dataset/train')`, which assigns
`class_indices` in **alphabetical folder-name order**. `dataset/train` in this
repo contains exactly the 15 folders above, so the table is the model output
order. The old `labels.txt` had **17 lines** — extra `Healthy` (line 1) and
`PlantVillage` (line 4) entries that are not class folders — which shifted
every label after them, so predictions were named wrongly. `labels.txt` is
now corrected to the 15 lines, and **`labels.json`** (read by both backend
and frontend) is the single source of truth.

**Remaining uncertainty, stated plainly:** the committed `best_model.h5`
(23.6 MB) output width was not inspected during the upgrade (TensorFlow was
not available in that environment). If the training run that produced it had
stray `Healthy`/`PlantVillage` folders inside `dataset/train`, the output
layer would have 17 units. The backend therefore checks output width at
inference: 15 → `labels.json` order, 17 → legacy 17-line order, anything
else → explicit error instead of silently wrong labels. One-line check on a
machine with TensorFlow: `load_model('best_model.h5').output_shape`.

## Run locally

Frontend (demo mode works with no backend):

```bash
python -m http.server 8000   # open http://localhost:8000
```

Backend (real inference needs TensorFlow + the committed `best_model.h5`):

```bash
python -m venv .venv && source .venv/bin/activate   # Python 3.11
pip install -r requirements.txt
uvicorn main:app --reload --port 8000
curl localhost:8000/health
curl -F file=@test_leaf.jpg localhost:8000/predict
```

Then set `window.API_BASE_URL = "http://localhost:8000"` in `config.js`
(or open the page with `?api=http://localhost:8000`). Without TensorFlow the
API still starts and `/predict` returns `{"demo": true, ...}` sample results.

CLI: `python predict.py test_leaf.jpg` (top-3).

Tests (no TensorFlow needed — mock model + demo fallback):

```bash
pip install fastapi httpx python-multipart Pillow numpy pytest
python -m pytest tests/ -q
```

## Deploy

1. **Backend → Render:** New → Blueprint → this repo (`render.yaml`), or a
   Python web service with build `pip install -r requirements.txt`, start
   `uvicorn main:app --host 0.0.0.0 --port $PORT`, Python 3.11.9.
   **Honest sizing note:** TensorFlow is heavy (~600 MB installed, ~1–2 GB
   RAM at import/inference). Render's free tier (512 MB) will very likely
   OOM loading the model and also spins down when idle; use an instance with
   ≥ 2 GB RAM for reliable real inference, or Hugging Face Spaces. If the
   model can't load, the API serves flagged demo responses instead of
   crashing. Set `CORS_ORIGINS` to your Vercel origin.
2. **Frontend → Vercel:** Import this repo as a static site (root directory =
   repo root, no build command). `vercel.json` is already present.
3. Put the Render URL into `config.js` (`API_BASE_URL`), redeploy the
   frontend, verify `/health` shows `model_loaded: true`, and replace the
   live-demo placeholders above.

### Future: in-browser inference (TF.js / ONNX)

Converting `best_model.h5` to TensorFlow.js (or ONNX Runtime Web) would let
the whole app run statically on Vercel with no backend. It was **not** done
in this upgrade: TensorFlow/ONNX tooling was not available in the upgrade
environment and the converted weights are binary shards that need a normal
git push. To do it later, on a machine with TensorFlow:

```bash
pip install tensorflow tensorflowjs
tensorflowjs_converter --input_format keras best_model.h5 tfjs_model/
```

Then load `tfjs_model/model.json` in `app.js`, keep the same 224×224 + ÷255
preprocessing and `labels.json` order, and parity-test predictions against
`predict.py` on `test_leaf.jpg` + a few `dataset/val` images before shipping.

## Dataset note

`dataset/` (≈331 MB of PlantVillage images) was committed to this repo
before `.gitignore` covered it. It is now gitignored so no *new* dataset
files get added, but already-tracked files remain in the repo and its
history. Removing them properly needs a deliberate history rewrite
(e.g. `git filter-repo --path dataset --invert-paths` + force-push, which
rewrites every commit SHA) or moving the dataset to Kaggle/Hugging Face and
linking it. That was **not** done here — decide first, since it breaks
existing clones/links. The stray taxi notebook under `ml/` is unrelated
leftover and can be removed in the same cleanup.

## Disclaimer

AI estimate only — not a substitute for expert agronomist advice. Confirm
before spraying chemicals or destroying plants. यह केवल एक अनुमान है; दवा
छिड़कने से पहले कृषि विशेषज्ञ से सलाह लें।
