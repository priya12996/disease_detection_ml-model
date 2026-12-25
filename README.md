# Plant Disease Detection

Upload a **bell pepper / potato / tomato** leaf photo and get the top-3 most
likely conditions (disease or healthy) with confidence, symptoms, treatment
and prevention guidance. The UI is in English.

**Live:** 🟢 [disease-detection-ml-model.vercel.app](https://disease-detection-ml-model.vercel.app)
_(real CNN inference in the browser — no demo mode, no backend needed)_

> **Real model, in your browser:** the trained Keras MobileNetV2 CNN
> (`best_model.h5`, 17 outputs) was converted to ONNX and runs on-device via
> ONNX Runtime Web (WASM). The model (~4.8 MB) downloads on first Analyze;
> your photo is never uploaded. If the model cannot load, the UI shows an
> error — it never substitutes sample/demo predictions.

## Architecture

```
Browser (static frontend, Vercel)
  index.html / style.css / app.js
  labels.json          <-- single source of truth for class order + disease info
  model-v1/manifest.json + chunk-*.b64.txt
                       <-- trained model as ONNX (float16 weights), stored as
                           base64 text chunks, decoded + SHA-256-checked in JS
  samples/             <-- real PlantVillage validation leaf photos (base64),
                           run through the same model path as user uploads
  ONNX Runtime Web 1.21.0 (CDN, WASM, single-threaded)
        |
        v
  resize 224x224 (nearest) -> pixels/255 -> MobileNetV2 CNN -> top-3 of 17

Optional FastAPI backend (main.py) — same model/preprocessing via TensorFlow,
for API use; the live frontend does not need it.
```

- **Model:** Keras MobileNetV2 transfer learning (`train_model.py`):
  ImageNet weights, last 30 layers fine-tuned, GAP → Dense(128) → Dropout(0.3)
  → Dense(17, softmax). Trained on a PlantVillage subset with augmentation +
  `rescale=1/255`.
- **Conversion (25 Dec 2026):** `tools/convert_h5_to_onnx.py` reads the layer
  graph + trained weights directly from `best_model.h5` (h5py, no TensorFlow
  needed), folds each BatchNormalization into the preceding convolution
  (exact at inference), and emits ONNX opset 13 with float16-stored weights
  (cast to float32 in-graph). Same trained weights — no retraining, no
  substitute model. ONNX size 4,776,816 bytes (fp32 would be ~9.1 MB;
  int8 was rejected: top-1 agreement with fp32 only 25/30 and confidence
  drift up to 0.83 on validation images).
- **Verified parity:** ONNX fp32 probabilities matched Keras (JAX backend,
  legacy-h5 config patched for Keras 3) to 4 decimal places on 12 labelled
  validation images; the shipped float16 ONNX agreed with fp32 on top-1 for
  **30/30** validation images (2 per class), max probability difference 0.045.
- **Accuracy — honest spot-check:** no validation accuracy was recorded during
  training. On 30 held-out `dataset/val` images (first 2 per class,
  nearest-resize + /255), the model was top-1 correct on **15/30**. It is
  strong on some classes (pepper bacterial spot, tomato healthy, tomato
  yellow leaf curl: 2/2 each) and weak/confused on others (potato late
  blight, tomato early blight, leaf mold: 0/2). Treat output as a first
  screening step, not a diagnosis. Retraining without the stray folders
  (below) is the obvious next improvement.
- **Preprocessing contract:** 224×224 resize (nearest-neighbour), pixels ÷ 255
  — exactly as in training (`rescale=1./255`). Not MobileNetV2
  `preprocess_input` (tested: worse), not BGR.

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

**But the shipped model has 17 outputs, not 15** (verified 17 Dec 2026 by
inspecting `best_model.h5` with h5py: Keras 2.13.1, input `(None,224,224,3)`,
final Dense(17, softmax), kernel `(128,17)`). At training time two extra
folders — `Healthy` (index 0) and `PlantVillage` (index 3) — were present, so
the correct order for this model is the original 17-line list, stored as
`legacy_labels_17` in `labels.json` and used by both the frontend and
`main.py`. Alternative mappings were spot-checked and scored worse
(first-15: 0/30, last-15: 12/30, legacy-17: 15/30). A top prediction of
`PlantVillage` is **not a diagnosis** — the UI says so and asks for a retake.
Leaves outside bell pepper/potato/tomato are out of scope; the model will
still force one of its 17 classes, so check the confidence and retake hint.

## Rebuild the ONNX model

```bash
pip install h5py onnx numpy   # no TensorFlow needed
python tools/convert_h5_to_onnx.py best_model.h5 model.onnx --mode fp16
# modes: fp32 (~9.1 MB), fp16 (shipped, ~4.8 MB), int8 (~2.4 MB, not shipped)
```

The shipped copy lives in `model-v1/` as base64 text chunks (the GitHub
snapshot push used for this repo accepts UTF-8 text only) with a manifest
recording byte size + SHA-256, which `app.js` verifies after download.

## Run locally

Frontend (real in-browser inference; needs internet once for the ONNX
Runtime Web CDN):

```bash
python -m http.server 8000   # open http://localhost:8000
```

Optional backend API (real inference needs Python 3.11 + TensorFlow +
`best_model.h5` from this repo root):

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --port 8000
curl localhost:8000/health
curl -F file=@test_leaf.jpg localhost:8000/predict
```

Without TensorFlow the API still starts and `/predict` returns
`{"demo": true, ...}` flagged sample results (backend only — the live
frontend has no demo path). CLI: `python predict.py test_leaf.jpg`.
`Dockerfile`/`render.yaml`/`SPACE_README.md` remain for hosting that API
(Hugging Face Spaces Docker recommended; Render free 512 MB likely OOMs
with TensorFlow).

Tests (no TensorFlow needed — mock models + frontend/model-integrity checks):

```bash
pip install -r requirements-test.txt
python -m pytest tests/ -q
```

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
