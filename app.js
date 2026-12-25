"use strict";
/* Plant Disease Detection — real CNN inference in the browser.
   MobileNetV2 (frozen ImageNet base) + ensemble of trained heads,
   42 classes, ONNX Runtime Web. Test-time augmentation: 5 views
   (original, flips, ±12° rotations) averaged. No demo path: if the
   model cannot load, the UI shows an error. */

const ORT_WASM_PATHS = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/";
const MODEL_MANIFEST_URL = "model-v3/manifest.json";
const MODEL_DIR = "model-v3/";
/* Cache-bust JSON/text assets: an earlier deploy served /samples/* as
   immutable for a year, so browsers kept the old sample list. Bump this
   whenever labels/samples change. */
const ASSET_VERSION = "v3";
const LOW_CONFIDENCE = 0.6;
const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;
const ALLOWED_TYPES = ["image/jpeg", "image/png", "image/webp"];
const ALLOWED_EXTENSIONS = [".jpg", ".jpeg", ".png", ".webp"];
const MIN_IMAGE_DIMENSION = 32;
const MAX_IMAGE_PIXELS = 50 * 1000 * 1000;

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
/* Hide any previous result as soon as a new photo/sample is chosen, so a
   stale prediction never sits under a new preview. */
function clearResult() {
  $("results-card").hidden = true;
  setStatus("");
}

let CLASSES = [];
let MODEL_LABELS = [];
let INFO_BY_ID = {};
let currentFile = null;
let currentSample = null; // real sample leaf with a known true label

const $ = (id) => document.getElementById(id);

async function loadLabels() {
  const res = await fetch("labels.json?" + ASSET_VERSION);
  if (!res.ok) throw new Error("labels.json HTTP " + res.status);
  const data = await res.json();
  CLASSES = data.classes;
  MODEL_LABELS = CLASSES.map((c) => c.id);
  if (MODEL_LABELS.length !== 42)
    throw new Error("labels.json classes must list the model's 42 outputs");
  INFO_BY_ID = {};
  for (const c of CLASSES) INFO_BY_ID[c.id] = c;
  const byCrop = {};
  for (const c of CLASSES) (byCrop[c.crop] ||= []).push(c.name);
  $("class-list").innerHTML = Object.entries(byCrop).map(([crop, names]) =>
    `<div class="class-chip"><strong>${esc(crop)}</strong>` +
    `<small>${esc(names.join(", "))}</small></div>`).join("");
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
    throw new Error("Model could not load — check your connection and reload.");
  setStatus("Loading model…");
  const manifestRes = await fetch(MODEL_MANIFEST_URL);
  if (!manifestRes.ok) throw new Error("Model manifest could not be loaded (HTTP " + manifestRes.status + ").");
  const manifest = await manifestRes.json();
  const chunkTexts = await Promise.all(manifest.chunks.map(async (name) => {
    const res = await fetch(MODEL_DIR + name);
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

/* Preprocess as in training (bilinear 224x224, /255) for 5 TTA views:
   original, horizontal flip, vertical flip, +12 and -12 degree rotations.
   Returns one NCHW batch [5, 3, 224, 224]. */
const TTA_VIEWS = [
  (ctx) => {},
  (ctx) => ctx.scale(-1, 1),
  (ctx) => ctx.scale(1, -1),
  (ctx) => ctx.rotate(12 * Math.PI / 180),
  (ctx) => ctx.rotate(-12 * Math.PI / 180),
];
async function preprocess(file) {
  const bmp = await createImageBitmap(file);
  try {
    const plane = 224 * 224;
    const input = new Float32Array(TTA_VIEWS.length * 3 * plane);
    const canvas = document.createElement("canvas");
    canvas.width = 224;
    canvas.height = 224;
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    TTA_VIEWS.forEach((view, v) => {
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.clearRect(0, 0, 224, 224);
      ctx.fillStyle = "#000";
      ctx.fillRect(0, 0, 224, 224);
      ctx.imageSmoothingEnabled = true;
      ctx.translate(112, 112);
      view(ctx);
      ctx.drawImage(bmp, -112, -112, 224, 224);
      const { data } = ctx.getImageData(0, 0, 224, 224);
      const base = v * 3 * plane;
      for (let i = 0; i < plane; i++) {
        input[base + i] = data[i * 4] / 255;
        input[base + plane + i] = data[i * 4 + 1] / 255;
        input[base + 2 * plane + i] = data[i * 4 + 2] / 255;
      }
    });
    return input;
  } finally {
    bmp.close?.();
  }
}

function toResult(probabilities) {
  if (probabilities.length !== MODEL_LABELS.length)
    throw new Error("Model returned " + probabilities.length +
      " outputs, expected " + MODEL_LABELS.length + " — refusing to guess labels.");
  const order = probabilities.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]).slice(0, 3);
  return {
    predictions: order.map(([p, i]) => {
      const label = MODEL_LABELS[i];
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
  setStatus("Analyzing…");
  const inputData = await preprocess(file);
  const tensor = new ort.Tensor("float32", inputData,
    [TTA_VIEWS.length, 3, 224, 224]);
  const outputs = await session.run({ input: tensor });
  const flat = outputs.probabilities.data;
  const n = MODEL_LABELS.length;
  const probabilities = new Array(n).fill(0);
  for (let v = 0; v < TTA_VIEWS.length; v++)
    for (let i = 0; i < n; i++) probabilities[i] += flat[v * n + i] / TTA_VIEWS.length;
  return toResult(probabilities);
}

function render(result) {
  const top = result.predictions[0];
  const info = INFO_BY_ID[top.label] || {};
  $("results-card").hidden = false;
  $("top-result").innerHTML =
    `<div class="top-name">${esc(top.crop)} — ${esc(top.disease)}</div>` +
    `<div class="top-hi">${(top.confidence * 100).toFixed(1)}% confidence</div>`;
  $("bars").innerHTML = result.predictions.map((p) =>
    `<div class="bar-row"><span>${esc(p.crop)} — ${esc(p.disease)}</span>` +
    `<strong>${(p.confidence * 100).toFixed(1)}%</strong>` +
    `<div class="bar-track"><div class="bar-fill${p.healthy ? " healthy" : ""}" ` +
    `style="width:${Math.max(2, p.confidence * 100)}%"></div></div></div>`).join("");
  const note = $("sample-note");
  if (currentSample) {
    const trueInfo = INFO_BY_ID[currentSample.true_label] || {};
    note.hidden = false;
    note.textContent = "True label: " +
      (trueInfo.crop ? trueInfo.crop + " — " + trueInfo.name : currentSample.true_label);
  } else {
    note.hidden = true;
  }
  const retake = $("retake");
  if (top.confidence < LOW_CONFIDENCE) {
    retake.hidden = false;
    retake.textContent = "Low confidence — try a clearer photo of one leaf.";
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
  clearResult();
  const metaError = validateUploadMeta(file);
  if (metaError) { $("preview").hidden = true; showError(metaError); return; }
  // Decode-check before enabling Analyze: a renamed/corrupt file with an
  // image MIME type would otherwise fail late with a confusing result.
  setStatus("");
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
    $("preview").hidden = true;
    $("analyze-btn").disabled = true;
    showError("That image could not be opened — please try a clear leaf photo.");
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
  setStatus("");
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
    setStatus("Done.");
  } catch (err) {
    $("results-card").hidden = true;
    showError(err.message || "The model could not analyze this photo — please try again.");
    setStatus("");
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
  const res = await fetch("samples/samples.json?" + ASSET_VERSION);
  if (!res.ok) return;
  const samples = await res.json();
  for (const sample of samples) {
    const b = document.createElement("button");
    b.className = "btn sample";
    b.textContent = sample.name;
    b.addEventListener("click", async () => {
      try {
        clearError();
        clearResult();
        const fileRes = await fetch(sample.file + "?" + ASSET_VERSION);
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
  .catch(() => showError("Could not load — please reload the page."));
