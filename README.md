# Plant Disease Detection

Upload a **bell pepper / potato / tomato** leaf photo and get the top-3 most
likely conditions (disease or healthy) with confidence, symptoms, treatment
and prevention guidance. The UI is in English.

**Live:** 🟢 [disease-detection-ml-model.vercel.app](https://disease-detection-ml-model.vercel.app)
_(real CNN inference in the browser — no demo mode, no backend needed)_

> **Real model, in your browser:** a retrained MobileNetV2 CNN (15 classes)
> exported to ONNX and run on-device via ONNX Runtime Web (WASM). The model
> (~4.8 MB) downloads on first Analyze; your photo is never uploaded. If the
> model cannot load, the UI shows an error — it never substitutes
> sample/demo predictions.

## Retrained model (v2, 25 Dec 2026) — what was used

- **Dataset (large):** Hugging Face `manoela/plantvillage` parquet —
  **20,638 PlantVillage images**, exactly the clean 15 pepper/potato/tomato
  classes (no stray folders). Stratified split, seed 42:
  **train 14,444 / val 3,097 / held-out test 3,097**. Per-class totals range
  from 152 (potato healthy) to 3,208 (tomato yellow leaf curl virus).
- **Architecture:** MobileNetV2 CNN (alpha 1.0, depthwise separable
  convolutions, inverted residual blocks), ImageNet-pretrained, input
  224×224×3, GlobalAveragePooling (1280-d) → Dense(128, ReLU) →
  Dropout(0.3) → Dense(15, softmax).
- **Transfer learning:** MobileNetV2 base **frozen** (feature extraction —
  full fine-tuning was not feasible on this CPU VM in reasonable time);
  only the Dense128 head was trained. This is stated plainly: the base
  weights are ImageNet weights, the head is trained on PlantVillage.
- **Augmentation (train only):** each train image also used in 2 augmented
  copies (horizontal/vertical flip, rotation ±25°, zoom crop 80–100%,
  brightness/contrast ±20%) → 43,332 training feature vectors. Val/test:
  no augmentation.
- **Preprocessing:** bilinear resize 224×224, pixels/255 in the browser;
  the ONNX graph scales to [-1, 1] (MobileNetV2 `preprocess_input`).
  Feature standardization (train mean/std) is folded into the head weights.
- **Training:** categorical cross-entropy, Adam lr 1e-3, batch 64,
  balanced class weights, weight decay 1e-4, early stopping on val loss
  (patience 5, restore best) — best epoch **9** of 14 run.
  Logistic-regression baseline on the same features: val 92.3%.
- **Measured metrics (no invented numbers):** val accuracy **93.7%**
  (3,097 images); held-out **test accuracy 93.3%** (2,888/3,097 shipped
  float16 ONNX full-pipeline: 93.25%). Per-class test precision/recall are
  in `model-v2/manifest.json` summary + training logs; weakest classes:
  tomato target spot (P 0.80 / R 0.86), tomato early blight (0.83 / 0.83),
  potato healthy precision 0.82 (only 23 test images, recall 1.00).
- **Old model comparison:** the previous 17-output model scored **68.1%**
  on the same 3,097-image test set (deployed-style argmax over 17 labels;
  note it may have seen some of these images in its own training, which
  biases the comparison in its favour — it still loses by ~25 points).
- **Serving:** ONNX (opset 13, float16-stored weights, BatchNorm folded,
  4,776,490 bytes) stored as base64 text chunks in `model-v2/`, SHA-256
  verified in the browser, run with ONNX Runtime Web 1.21.0 (WASM,
  single-threaded). Rebuild tools: `tools/build_onnx.py`,
  `tools/extract_features.py`, `tools/train_head.py`.

## Architecture

```
Browser (static frontend, Vercel)
  index.html / style.css / app.js
  labels.json          <-- 15 classes + disease info (single source of truth)
  model-v2/manifest.json + chunk-*.b64.txt
                       <-- retrained CNN as ONNX, base64 text chunks,
                           decoded + SHA-256-checked in JS
  samples/             <-- real PlantVillage leaf photos (base64), run
                           through the same model path as user uploads
  ONNX Runtime Web 1.21.0 (CDN, WASM)
        |
        v
  bilinear resize 224x224 -> /255 -> MobileNetV2 CNN -> top-3 of 15

Optional FastAPI backend (main.py) — serves the OLD best_model.h5 via
TensorFlow for API use; the live frontend does not need it.
```

## Old model (v1) — history

The original `best_model.h5` (Keras 2.13.1 MobileNetV2, last 30 layers
fine-tuned, GAP → Dense128 → Dropout0.3 → Dense17 softmax, trained with
`rescale=1/255`, augmentation rotation 40°/shear/shift/zoom/flips, Adam,
categorical cross-entropy, up to 50 epochs, early stopping patience 5) was
converted to ONNX on 25 Dec 2026 and briefly served live from `model-v1/`.
It had 17 outputs because two stray folders (`Healthy`, `PlantVillage`)
were present at training time; spot-check accuracy was 15/30 and 68.1% on
the v2 test set above, so v2 replaced it the same day. `tools/convert_h5_to_onnx.py`
is that converter; `labels.json` still records `legacy_labels_17` for it.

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

The retrained v2 model covers exactly these 15 classes, in this order.
(The old v1 model had 17 outputs because two stray folders — `Healthy` and
`PlantVillage` — were present at its training time; see history above.)
Leaves outside bell pepper/potato/tomato are out of scope; the model will
still force one of its 15 classes, so check the confidence and retake hint.

## Rebuild the ONNX model

```bash
pip install h5py onnx numpy   # no TensorFlow needed
python tools/convert_h5_to_onnx.py best_model.h5 model.onnx --mode fp16
# modes: fp32 (~9.1 MB), fp16 (shipped, ~4.8 MB), int8 (~2.4 MB, not shipped)
```

The v1 copy lives in `model-v1/` and the shipped v2 copy in `model-v2/`,
both as base64 text chunks (the GitHub snapshot push used for this repo
accepts UTF-8 text only) with manifests recording byte size + SHA-256,
which `app.js` verifies after download.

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
