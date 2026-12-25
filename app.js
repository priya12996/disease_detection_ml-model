"use strict";
/* Plant Disease Detection frontend — real CNN inference in the browser.
   The trained Keras MobileNetV2 model (best_model.h5, 17 outputs) was
   converted to ONNX (float16 weights, BatchNorm folded; see
   tools/convert_h5_to_onnx.py and model-v1/manifest.json) and runs here via
   ONNX Runtime Web (WASM). There is NO demo/sample prediction path: if the
   model cannot load, the UI shows an error instead of a fake result.
   Labels/info come from labels.json — the same single source of truth the
   optional FastAPI backend (main.py) reads. Output order is
   labels.json "legacy_labels_17" (the shipped model has 17 outputs).
   Preprocessing matches training exactly: resize 224x224, pixels / 255. */

const ORT_WASM_PATHS = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
const MODEL_MANIFEST_URL = "model-v1/manifest.json";
const LOW_CONFIDENCE = 0.6;
const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;
const ALLOWED_TYPES = ["image/jpeg", "image/png", "image/webp"];
const ALLOWED_EXTENSIONS = [".jpg", ".jpeg", ".png", ".webp"];
const MIN_IMAGE_DIMENSION = 32;
const MAX_IMAGE_PIXELS = 50 * 1000 * 1000;

/* Display info for the two extra classes the shipped 17-output model can
   return (mirrors LEGACY_EXTRA_INFO in main.py). They have no disease card
   in labels.json; never render nulls. */
const LEGACY_EXTRA_INFO = {
  Healthy: {
    crop: "Leaf", name: "Healthy", healthy: true,
    symptoms: "Model's generic 'Healthy' class (from training folders).",
    treatment: "No treatment suggested by this class. Keep monitoring.",
    prevention: "Regular scouting, balanced fertiliser, good airflow.",
  },
  PlantVillage: {
    crop: "Leaf", name: "Uncertain (PlantVillage class)", healthy: null,
    symptoms: "The model picked its stray 'PlantVillage' training class, which is not a real diagnosis.",
    treatment: "Do not act on this result — retake a close, well-lit photo of a single leaf and try again.",
    prevention: "—",
  },
};

/* Upload validation (metadata stage; decode/size checks follow in setFile).
   Some browsers report an empty MIME type for camera/gallery picks, so a
   known extension is accepted there -- the decode check still rejects
   anything that is not a real image. */
function validateUploadMeta(file) {
  if (!file) return "Please choose a leaf photo first.";
  const name = String(file.name || "").toLowerCase();
  const typeOk = ALLOWED_TYPES.includes(file.type) ||
    (!file.type && ALLOWED_EXTENSIONS.some((ext) => name.endsWith(ext)));
  if (!typeOk) return "Please choose a JPG, PNG or WebP photo.";
  if (!file.size) return "That file is empty (0 bytes) — please choose another photo.";
  if (file.size > MAX_UPLOAD_BYTES) return "That photo is larger than 10 MB — please choose a smaller one.";
  return null;
}

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function showError(message) {
  const box = $("error-box");
  box.textContent = message;
  box.hidden = false;
}
function clearError() { $("error-box").hidden = true; }
function setStatus(message) { $("status").textContent = message; }

let CLASSES = [];        // 15 labelled classes with disease info
let LEGACY_LABELS = [];  // 17-output order of the shipped trained model
let INFO_BY_ID = {};     // label id -> display info (15 classes + 2 extras)
let currentFile = null;
let currentSample = null; // real sample leaf with a known true label

const $ = (id) => document.getElementById(id);

async function loadLabels() {
  const res = await fetch("labels.json");
  if (!res.ok) throw new Error("labels.json HTTP " + res.status);
  const data = await res.json();
  CLASSES = data.classes;
  LEGACY_LABELS = data.legacy_labels_17;
  if (!Array.isArray(LEGACY_LABELS) || LEGACY_LABELS.length !== 17)
    throw new Error("labels.json legacy_labels_17 must list the model's 17 outputs");
  INFO_BY_ID = { ...LEGACY_EXTRA_INFO };
  for (const c of CLASSES) INFO_BY_ID[c.id] = c;
  $("class-list").innerHTML = CLASSES.map((c) =>
    `<div class="class-chip"><strong>${esc(c.crop)} — ${esc(c.name)}</strong>` +
    `<small>${c.healthy ? "Healthy class" : "Disease class"}</small></div>`).join("");
}

/* ---- trained-model loading (ONNX Runtime Web, WASM) ---- */
let sessionPromise = null;

function base64ToBytes(b64) {
  const clean = b64.replace(/\s+/g, "");
  const binary = atob(clean);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) bytes[i] = binary.charCodeAt(i);
  return bytes;
}

async function sha256Hex(bytes) {
  if (!crypto?.subtle) return null;
  const digest = await crypto.subtle.digest("SHA-256", bytes);
  return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

async function loadModel() {
  if (typeof ort === "undefined")
    throw new Error("ONNX Runtime Web did not load (CDN unreachable) — check your connection and reload the page.");
  setStatus("Loading the trained CNN model (first time only, ~4.8 MB)…");
  const manifestRes = await fetch(MODEL_MANIFEST_URL);
  if (!manifestRes.ok) throw new Error("Model manifest could not be loaded (HTTP " + manifestRes.status + ").");
  const manifest = await manifestRes.json();
  const chunkTexts = await Promise.all(manifest.chunks.map(async (name) => {
    const res = await fetch("model-v1/" + name);
    if (!res.ok) throw new Error("Model chunk " + name + " could not be loaded (HTTP " + res.status + ").");
    return res.text();
  }));
  const modelBytes = base64ToBytes(chunkTexts.join(""));
  if (manifest.onnx_bytes && modelBytes.length !== manifest.onnx_bytes)
    throw new Error("Downloaded model size does not match the manifest — please reload and try again.");
  const hash = await sha256Hex(modelBytes);
  if (hash && manifest.onnx_sha256 && hash !== manifest.onnx_sha256)
    throw new Error("Downloaded model failed its integrity check — please reload and try again.");
  ort.env.wasm.wasmPaths = ORT_WASM_PATHS;
  ort.env.wasm.numThreads = 1; // single-threaded: no COOP/COEP headers needed
  const session = await ort.InferenceSession.create(modelBytes, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });
  return session;
}

function getSession() {
  if (!sessionPromise) {
    sessionPromise = loadModel().catch((err) => {
      sessionPromise = null; // allow retry on the next Analyze click
      throw err;
    });
  }
  return sessionPromise;
}

/* Preprocess exactly as in training (train_model.py): resize to 224x224
   (nearest-neighbour, like Keras load_img / ImageDataGenerator) and rescale
   pixels by 1/255. NOT MobileNetV2 preprocess_input. Returns NCHW float32. */
async function preprocess(file) {
  const bmp = await createImageBitmap(file);
  try {
    const canvas = document.createElement("canvas");
    canvas.width = 224;
    canvas.height = 224;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(bmp, 0, 0, 224, 224);
    const { data } = ctx.getImageData(0, 0, 224, 224);
    const input = new Float32Array(3 * 224 * 224);
    const plane = 224 * 224;
    for (let i = 0; i < plane; i++) {
      input[i] = data[i * 4] / 255;             // R
      input[plane + i] = data[i * 4 + 1] / 255; // G
      input[2 * plane + i] = data[i * 4 + 2] / 255; // B
    }
    return input;
  } finally {
    bmp.close?.();
  }
}

function toResult(probabilities) {
  if (probabilities.length !== LEGACY_LABELS.length)
    throw new Error("Model returned " + probabilities.length +
      " outputs, expected " + LEGACY_LABELS.length + " — refusing to guess labels.");
  const order = probabilities.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]).slice(0, 3);
  return {
    predictions: order.map(([p, i]) => {
      const label = LEGACY_LABELS[i];
      const info = INFO_BY_ID[label] || {};
      return {
        index: i, label,
        crop: info.crop || "Leaf",
        disease: info.name || label,
        healthy: info.healthy ?? null,
        confidence: Math.round(p * 10000) / 10000,
      };
    }),
  };
}

async function predict(file) {
  const session = await getSession();
  setStatus("Analyzing with the trained MobileNetV2 CNN…");
  const inputData = await preprocess(file);
  const tensor = new ort.Tensor("float32", inputData, [1, 3, 224, 224]);
  const outputs = await session.run({ input: tensor });
  const probabilities = Array.from(outputs.probabilities.data);
  return toResult(probabilities);
}

function render(result) {
  const top = result.predictions[0];
  const info = INFO_BY_ID[top.label] || {};
  $("results-card").hidden = false;
  $("top-result").innerHTML =
    `<div class="top-name">${esc(top.crop)} — ${esc(top.disease)}</div>` +
    `<div class="top-hi">${(top.confidence * 100).toFixed(1)}% confidence (trained CNN, in-browser)</div>`;
  $("bars").innerHTML = result.predictions.map((p) =>
    `<div class="bar-row"><span>${esc(p.crop)} — ${esc(p.disease)}</span>` +
    `<strong>${(p.confidence * 100).toFixed(1)}%</strong>` +
    `<div class="bar-track"><div class="bar-fill${p.healthy ? " healthy" : ""}" ` +
    `style="width:${Math.max(2, p.confidence * 100)}%"></div></div></div>`).join("");
  const note = $("sample-note");
  if (currentSample) {
    const trueInfo = INFO_BY_ID[currentSample.true_label] || {};
    note.hidden = false;
    note.textContent = "Sample true label: " +
      (trueInfo.crop ? trueInfo.crop + " — " + trueInfo.name : currentSample.true_label) +
      ". The prediction above is the trained model's own output on this photo.";
  } else {
    note.hidden = true;
  }
  const retake = $("retake");
  if (top.label === "PlantVillage") {
    retake.hidden = false;
    retake.textContent = "The model picked its stray “PlantVillage” training class, which is not a diagnosis — please retake a close, well-lit photo of a single bell pepper, potato or tomato leaf.";
  } else if (top.confidence < LOW_CONFIDENCE) {
    retake.hidden = false;
    retake.textContent = "Low confidence — please retake a close, well-lit photo of a single leaf against a plain background. Leaves outside bell pepper / potato / tomato are outside this model's classes.";
  } else {
    retake.hidden = true;
  }
  const cards = [["Symptoms", info.symptoms],
                 ["Treatment", info.treatment],
                 ["Prevention", info.prevention]];
  $("info-cards").innerHTML = `<div class="info-grid">` + cards
    .filter(([, v]) => v)
    .map(([h, v]) => `<div class="info-card"><h3>${h}</h3><p>${esc(v)}</p></div>`).join("") + `</div>`;
  $("results-card").scrollIntoView({ behavior: "smooth", block: "nearest" });
}

/* ---- upload handling ---- */
let previewUrl = null;
let fileToken = 0;
async function setFile(file, sample = null) {
  if (!file) return;
  const token = ++fileToken;
  clearError();
  const metaError = validateUploadMeta(file);
  if (metaError) { showError(metaError); return; }
  // Decode-check before enabling Analyze: a renamed/corrupt file with an
  // image MIME type would otherwise fail late with a confusing result.
  setStatus("Checking the photo…");
  try {
    const bmp = await createImageBitmap(file);
    const { width, height } = bmp;
    bmp.close?.();
    if (width < MIN_IMAGE_DIMENSION || height < MIN_IMAGE_DIMENSION)
      throw new Error("too-small");
    if (width * height > MAX_IMAGE_PIXELS) throw new Error("too-many-pixels");
  } catch {
    if (token !== fileToken) return;
    currentFile = null; currentSample = null;
    $("analyze-btn").disabled = true;
    showError("That image could not be opened, is smaller than 32×32 pixels, or is too large in pixels — please try a clear leaf photo.");
    setStatus("");
    return;
  }
  if (token !== fileToken) return; // a newer file was chosen meanwhile
  currentSample = sample;
  currentFile = file;
  if (previewUrl) URL.revokeObjectURL(previewUrl);
  previewUrl = URL.createObjectURL(file);
  const img = $("preview");
  img.src = previewUrl; img.hidden = false;
  $("analyze-btn").disabled = false;
  setStatus(file.name + " ready — press Analyze.");
}

const dz = $("dropzone");
dz.addEventListener("click", () => $("file-input").click());
dz.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") $("file-input").click(); });
["dragover", "dragenter"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("drag"); }));
["dragleave", "drop"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("drag"); }));
dz.addEventListener("drop", (e) => setFile(e.dataTransfer.files[0]));
$("file-input").addEventListener("change", (e) => { setFile(e.target.files[0]); e.target.value = ""; });
$("camera-input").addEventListener("change", (e) => { setFile(e.target.files[0]); e.target.value = ""; });

$("analyze-btn").addEventListener("click", async () => {
  if (!currentFile) return;
  const btn = $("analyze-btn");
  btn.disabled = true;
  btn.setAttribute("aria-busy", "true");
  clearError();
  $("spinner").hidden = false;
  try {
    render(await predict(currentFile));
    setStatus("Done — prediction from the trained CNN model.");
  } catch (err) {
    $("results-card").hidden = true;
    showError(err.message || "The model could not analyze this photo — please try again.");
    setStatus("No result — please see the message above.");
  } finally {
    $("spinner").hidden = true;
    btn.removeAttribute("aria-busy");
    btn.disabled = false;
  }
});

/* ---- real sample leaves (PlantVillage validation photos, base64 text) ----
   Samples run through the exact same trained-model path as user uploads.
   The button shows the sample's true label; the result is whatever the
   model actually predicts. */
async function loadSamples() {
  const res = await fetch("samples/samples.json");
  if (!res.ok) return;
  const samples = await res.json();
  for (const sample of samples) {
    const b = document.createElement("button");
    b.className = "btn sample";
    b.textContent = sample.name;
    b.addEventListener("click", async () => {
      try {
        clearError();
        setStatus("Loading sample photo…");
        const fileRes = await fetch(sample.file);
        if (!fileRes.ok) throw new Error("Sample photo could not be loaded (HTTP " + fileRes.status + ").");
        const bytes = base64ToBytes(await fileRes.text());
        const file = new File([bytes], sample.name.replace(/[^a-z0-9]+/gi, "_") + ".jpg",
          { type: "image/jpeg" });
        await setFile(file, sample);
        if (currentFile) $("analyze-btn").click();
      } catch (err) {
        showError(err.message);
        setStatus("");
      }
    });
    $("sample-row").appendChild(b);
  }
}

loadLabels()
  .then(loadSamples)
  .catch(() => {
    $("class-list").textContent = "Could not load labels.json — serve this folder over HTTP (not file://).";
  });
