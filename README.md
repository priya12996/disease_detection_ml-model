# Plant Disease Detection

Upload a leaf photo and get the top-3 most likely conditions (disease or
healthy) with confidence, symptoms, treatment and prevention guidance.
**42 classes across 15 crops:** apple, blueberry, cherry, corn (maize),
grape, orange, peach, bell pepper, potato, raspberry, rose, soybean,
squash, strawberry and tomato. The UI is in English, with minimal text.

**Live:** 🟢 [disease-detection-ml-model.vercel.app](https://disease-detection-ml-model.vercel.app)
_(real CNN inference in the browser — no demo mode, no backend needed)_

> **Real model, in your browser:** a MobileNetV2 CNN with an ensemble of
> 6 trained heads (42 classes), exported to ONNX and run on-device via
> ONNX Runtime Web (WASM). The model (~7.2 MB) downloads on first Analyze;
> your photo is never uploaded. If the model cannot load, the UI shows an
> error — it never substitutes sample/demo predictions.

## Model v3 (26 Dec 2026) — what was used

- **Dataset (expanded):** full PlantVillage, **38 classes / 54,305 images**
  (Hugging Face `BrandonFors/Plant-Diseases-PlantVillage-Dataset` parquet)
  **+ rose, 4 classes / 10,000 augmented images** (Hugging Face
  `Project-AgML/roseleafset_disease_classification`, CC-BY-4.0; augmented
  set derived from 3,113 originals — black spot, dry leaf, healthy,
  leaf holes). Total **64,305 images, 42 classes**. Stratified split,
  seed 42: **train 45,013 / val 9,646 / held-out test 9,646**.
- **Architecture:** MobileNetV2 CNN (alpha 1.0, depthwise separable
  convolutions, inverted residual blocks), ImageNet-pretrained, input
  224×224×3, GlobalAveragePooling (1280-d) → ensemble of 6 MLP heads
  (4× Dense128 + 2× Dense256, ReLU, Dropout 0.3–0.4) → Dense(42, softmax)
  each; head probabilities are averaged inside the ONNX graph.
- **Transfer learning:** MobileNetV2 base **frozen** (feature extraction —
  full fine-tuning was not feasible on this CPU VM in reasonable time);
  only the heads were trained. Stated plainly: base weights are ImageNet
  weights, heads are trained on PlantVillage + rose.
- **Augmentation (train only):** each train image also used in 1 strongly
  augmented copy (flips, rotation ±35°, shear, zoom crop 70–100%,
  brightness/contrast/colour/sharpness jitter, cutout) → 90,026 training
  feature vectors.
- **Test-time augmentation (TTA):** the browser runs 5 views of the photo
  (original, horizontal flip, vertical flip, +12° and −12° rotations) as
  one batch and averages probabilities. On the earlier 15-class model TTA
  + head ensemble lifted val accuracy from 93.7% to 96.5%.
- **Preprocessing:** bilinear resize 224×224, pixels/255 in the browser;
  the ONNX graph scales to [-1, 1] (MobileNetV2 `preprocess_input`).
  Feature standardization (train mean/std) is folded into head weights.
- **Training:** categorical cross-entropy with label smoothing 0.05,
  Adam lr 1e-3 with cosine decay, batch 128, balanced / sqrt class
  weights, early stopping on val loss (restore best). Heads differ by
  seed, hidden size, dropout and class-weight mode.
- **Measured metrics (no invented numbers):** val accuracy **98.2%**
  (9,646 images, TTA + ensemble); held-out **test accuracy 98.4%**
  (9,646 images). PlantVillage-only test: **98.1%** (8,146). Rose test:
  99.7% (1,500) — optimistic, because the rose split came from an
  augmented set (augmented copies of one original can land in both train
  and test). On the original 15 pepper/potato/tomato classes within this
  test set: **96.7%** (3,420 images), up from v2's 93.3% — more coverage
  *and* higher accuracy. Weakest test classes: corn cercospora (gray
  leaf spot) recall 0.82, potato healthy 0.87, tomato target spot 0.87,
  tomato early blight 0.88. Per-crop test accuracy ranges 96.4% (tomato)
  to 100% (blueberry, orange, raspberry, squash, strawberry).
- **Field-photo caveat:** training images are lab-style single leaves.
  Real field photos (background clutter, several leaves) get lower,
  more honest confidence — the page asks for a clearer photo below 60%.
- **Serving:** ONNX (opset 13, float16-stored weights, BatchNorm folded,
  7,159,250 bytes, dynamic batch) stored as base64 text chunks in
  `model-v3/`, SHA-256 verified in the browser, run with ONNX Runtime
  Web 1.21.0 (WASM). Rebuild tools: `tools/build_onnx.py` (ensemble
  heads supported), `tools/extract_features.py`, `tools/train_head.py`.

## Architecture

```
Browser (static frontend, Vercel)
  index.html / style.css / app.js
  labels.json          <-- 42 classes + disease info (single source of truth)
  model-v3/manifest.json + chunk-*.b64.txt
                       <-- CNN ensemble as ONNX, base64 text chunks,
                           decoded + SHA-256-checked in JS
  samples/             <-- real leaf photos (base64), run through the
                           same model path as user uploads
  ONNX Runtime Web 1.21.0 (CDN, WASM)
        |
        v
  5 TTA views -> bilinear resize 224x224 -> /255 -> MobileNetV2 CNN
  + 6-head ensemble -> averaged probabilities -> top-3 of 42

Optional FastAPI backend (main.py) — serves the OLD best_model.h5 via
TensorFlow for API use; the live frontend does not need it.
```

## History

- **v2 (25 Dec 2026):** retrained clean 15-class model (bell pepper /
  potato / tomato, 20,638 PlantVillage images, single Dense128 head),
  val 93.7%, held-out test 93.3%. Still in `model-v2/`.
- **v1:** original `best_model.h5` (Keras MobileNetV2, 17 outputs because
  two stray folders — `Healthy`, `PlantVillage` — were present at
  training time) scored 68.1% on the v2 test set. In `model-v1/`;
  `labels.json` records `legacy_labels_17` for it.
- **v3 (26 Dec 2026):** expanded to all PlantVillage crops + rose
  (42 classes), strong augmentation, label smoothing, 6-head ensemble
  and 5-view TTA — test 98.4% overall, 96.7% on the original 15 classes.

## Classes

`labels.json` is the single source of truth: 42 classes grouped by crop
(apple 4, blueberry 1, cherry 2, corn 4, grape 4, orange 1, peach 2,
bell pepper 2, potato 3, raspberry 1, rose 4, soybean 1, squash 1,
strawberry 2, tomato 10), each with symptoms / treatment / prevention.
The page lists them under "Supported crops". A leaf from a crop outside
this list will still be forced into one of the 42 classes — check the
confidence and retake hint.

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
done here — decide first, since it breaks existing clones/links.
`.dockerignore` keeps the dataset out of the backend image.

## Disclaimer

AI estimate only — not a substitute for expert agronomist advice. Confirm
before spraying chemicals or destroying plants.
