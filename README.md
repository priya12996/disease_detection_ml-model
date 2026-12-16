# Plant Disease Detection — पौधों की बीमारी पहचान

Upload a **bell pepper / potato / tomato** leaf photo and get the top-3 most
likely conditions (disease or healthy) with confidence, symptoms, treatment
and prevention guidance in English + Hindi headings.

**Live demo:** 🟢 [disease-detection-ml-model.vercel.app](https://disease-detection-ml-model.vercel.app) _(demo mode)_
**API:** _real model backend ready to deploy — Hugging Face Spaces steps below_

> **Demo mode:** until the backend is deployed and `API_BASE_URL` is set in
> Vercel, the frontend runs in a clearly-labelled demo mode with sample
> predictions. It never pretends demo output came from the trained model.
> Bundled sample buttons always show their known label, marked as demo.

## Architecture

```
Browser (static frontend, Vercel)
  index.html / style.css / app.js / config.js
  api/config.js  <-- hands the Vercel API_BASE_URL env var to the page
  labels.json    <-- single source of truth for class order + disease info
        |  POST /predict (multipart image, JPG/PNG/WebP, max 10 MB)
        v
FastAPI backend (Hugging Face Spaces Docker, or Render)  main.py
  resize 224x224 -> /255 -> best_model.h5 (MobileNetV2) -> top-3 JSON
  GET /health (model status), GET /labels, env-driven CORS,
  upload validation (type/size/magic bytes/pixels), per-IP rate limit,
  structured error JSON, flagged demo fallback if the model can't load
```

- **Model:** Keras MobileNetV2 transfer learning (`train_model.py`):
  ImageNet weights, last 30 layers fine-tuned, GAP → Dense(128) → Dropout(0.3)
  → softmax. Trained on a PlantVillage subset with augmentation +
  `rescale=1/255`.
- **Verified model facts (17 Dec 2026):** `best_model.h5` (23,659,472 bytes)
  was inspected directly with h5py — Keras **2.13.1**, input
  `(None, 224, 224, 3)`, final layer **Dense(17, softmax)**, kernel
  `(128, 17)`. Real inference therefore needs a Keras-2 TensorFlow
  (`tensorflow-cpu==2.15.0` on Python 3.11, pinned in `requirements.txt`);
  TF ≥ 2.16 (Keras 3) legacy `.h5` loading is unreliable for this file.
- **Accuracy: unknown.** No validation accuracy / confusion matrix was
  recorded during training, and none is claimed here.
- **Preprocessing contract:** 224×224 resize, pixels ÷ 255 — exactly as in
  training (`rescale=1./255`). Not MobileNetV2 `preprocess_input`.

## Classes — read this before trusting a label

`train_model.py` uses `flow_from_directory('dataset/train')` (alphabetical
folder order) and writes `labels.txt` from `class_indices`. The 15 folders
now in `dataset/train` are, alphabetically:

`Pepper__bell___Bacterial_spot, Pepper__bell___healthy, Potato___Early_blight,
Potato___Late_blight, Potato___healthy, Tomato_Bacterial_spot,
Tomato_Early_blight, Tomato_Late_blight, Tomato_Leaf_Mold,
Tomato_Septoria_leaf_spot, Tomato_Spider_mites_Two_spotted_spider_mite,
Tomato__Target_Spot, Tomato__Tomato_YellowLeaf__Curl_Virus,
Tomato__Tomato_mosaic_virus, Tomato_healthy`

**But the shipped model has 17 outputs, not 15** (verified above). At
training time two extra folders — `Healthy` (index 0) and `PlantVillage`
(index 3) — were present, so the correct order for this model is the
original 17-line list, stored as `legacy_labels_17` in `labels.json`.
`main.py` checks output width at inference: 17 → legacy order, 15 →
`labels.json` classes (only after a retrain), anything else → explicit
error instead of silently wrong labels. A top prediction of `PlantVillage`
is **not a diagnosis** — the API/UI say so and ask for a retake. What images
were in those two stray folders, and the model's accuracy, remain unknown.

## Deploy the real backend — Hugging Face Spaces (recommended, free)

Free CPU Spaces have enough RAM for TensorFlow; Render's free 512 MB does
not (see below). Priya's steps (~5 minutes, mostly waiting for the build):

1. **Sign up / log in** at [huggingface.co](https://huggingface.co)
   (Continue with GitHub is fine), then **New → Space**. Name it e.g.
   `plant-disease-api`, SDK: **Docker**, template: **Blank**, hardware:
   **CPU basic (free)**, visibility: Public. Create Space.
2. **Upload 6 files** to the Space (Files tab → Add file → Upload files):
   `Dockerfile`, `main.py`, `labels.json`, `requirements.txt`,
   `best_model.h5` (download it from this GitHub repo first — 23.6 MB),
   and `SPACE_README.md` **renamed to `README.md`**. Commit. The Space
   builds automatically (first build ~5–10 min for TensorFlow).
3. When the Space shows **Running**, open
   `https://<your-username>-plant-disease-api.hf.space/health` and check
   `"model_loaded": true` and `"model_output_width": 17`. If
   `model_loaded` is false, `demo_reason` on that page says why.
4. **Connect the frontend:** Vercel → `disease-detection-ml-model` project →
   Settings → Environment Variables → add
   `API_BASE_URL = https://<your-username>-plant-disease-api.hf.space`
   (no trailing slash) → Deployments → Redeploy. Open the live site: the
   demo banner should switch to "Backend connected". No code edit needed —
   `api/config.js` passes the env var to the page.

Optional Space setting: `CORS_ORIGINS=https://disease-detection-ml-model.vercel.app`
(unset already allows `*.vercel.app`).

### Alternative: Render

`render.yaml` is a ready blueprint (Python 3.11.9, health check `/health`).
**Honest sizing note:** TensorFlow needs roughly 1–2 GB RAM at
import/inference. Render free/starter (512 MB) will very likely OOM and
serve flagged demo responses; the blueprint therefore selects the
`standard` (2 GB) plan. Use HF Spaces if you want it free.

## Run locally

Frontend (demo mode works with no backend):

```bash
python -m http.server 8000   # open http://localhost:8000
```

Backend (real inference needs Python 3.11 + TensorFlow + `best_model.h5`
from this repo root):

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --port 8000
curl localhost:8000/health
curl -F file=@test_leaf.jpg localhost:8000/predict
```

Then open the frontend with `?api=http://localhost:8000`, or set
`API_BASE_URL` in Vercel / `window.API_BASE_URL` in `config.js`.
Without TensorFlow the API still starts and `/predict` returns
`{"demo": true, ...}` sample results. CLI: `python predict.py test_leaf.jpg`.

Tests (no TensorFlow needed — mock models, incl. a 17-output mock):

```bash
pip install -r requirements-test.txt
python -m pytest tests/ -q   # 15 tests
```

## Why not in-browser TF.js / ONNX? (feasibility, re-checked 17 Dec 2026)

Conversion was re-attempted on paper with fresh evidence and is **not
shippable from this environment**, so it was not faked:

- The model was not in the local workspace (only in this GitHub repo,
  23.6 MB); it was downloaded and verified (git blob SHA matches), and its
  17-output/Keras-2.13.1 shape confirmed via h5py.
- Disk is no longer the blocker (~148 GB free), but the shared VM had only
  ~0.2–0.3 GB RAM available — importing TensorFlow (1–2 GB) risks OOM.
  The local Python is 3.12, for which the Keras-2 TF 2.15 line has no
  wheels; TF 2.16+/Keras 3 may not load this legacy `.h5` cleanly.
- Even a successful conversion produces binary weight shards
  (TF.js/ONNX, ~9–14 MB), and the GitHub snapshot push used for this repo
  only accepts UTF-8 text files (16 MiB total) — the converted model
  cannot be committed through it. A normal `git push` from Priya's laptop
  could, after converting there with Python 3.11 + TF 2.15 and
  parity-testing against `predict.py` on labelled `dataset/val` images
  (remember: 17 outputs, legacy order).

The HF Spaces backend above reaches real inference sooner, with no
conversion risk.

## Dataset note

`dataset/` (≈331 MB of PlantVillage images) was committed before
`.gitignore` covered it. It is now gitignored so no *new* dataset files get
added, but already-tracked files remain in the repo and its history.
Removing them properly needs a deliberate history rewrite
(e.g. `git filter-repo --path dataset --invert-paths` + force-push) or
moving the dataset to Kaggle/Hugging Face and linking it. That was **not**
done here — decide first, since it breaks existing clones/links. The stray
taxi notebook under `ml/` is unrelated leftover and can be removed in the
same cleanup. `.dockerignore` keeps the dataset out of the backend image.

## Disclaimer

AI estimate only — not a substitute for expert agronomist advice. Confirm
before spraying chemicals or destroying plants. यह केवल एक अनुमान है; दवा
छिड़कने से पहले कृषि विशेषज्ञ से सलाह लें।
