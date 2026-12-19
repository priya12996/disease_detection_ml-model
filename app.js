"use strict";
/* Plant Disease Detection frontend.
   Labels/info come from labels.json — the same single source of truth the
   FastAPI backend reads. If no backend is configured/reachable, the UI runs
   in clearly-labelled DEMO mode with deterministic sample predictions. */

const params = new URLSearchParams(location.search);
let API_BASE = (params.get("api") || window.API_BASE_URL || "").replace(/\/$/, "");
const LOW_CONFIDENCE = 0.6;
const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;
const ALLOWED_TYPES = ["image/jpeg", "image/png", "image/webp"];
const ALLOWED_EXTENSIONS = [".jpg", ".jpeg", ".png", ".webp"];
const MIN_IMAGE_DIMENSION = 32;
const MAX_IMAGE_PIXELS = 50 * 1000 * 1000; // matches the backend cap

/* Upload validation (metadata stage; decode/size checks follow in setFile).
   Some browsers report an empty MIME type for camera/gallery picks, so a
   known extension is accepted there -- the decode check and the backend
   magic-byte check still reject anything that is not a real image. */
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

/* Backend URL resolution order: ?api= > config.js > Vercel API_BASE_URL env
   (served by /api/config) > demo mode. */
async function resolveApiBase() {
  if (API_BASE) return API_BASE;
  try {
    const res = await fetch("api/config");
    if (res.ok) {
      const data = await res.json();
      if (data.apiBaseUrl) API_BASE = String(data.apiBaseUrl).replace(/\/$/, "");
    }
  } catch { /* static hosting without the function: stay in demo mode */ }
  return API_BASE;
}

const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) =>
  ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

function showError(message) {
  const box = $("error-box");
  box.textContent = message;
  box.hidden = false;
}
function clearError() { $("error-box").hidden = true; }

let CLASSES = [];
let currentFile = null;
let backendLive = false;
let currentSample = null; // bundled sample with a known label

const $ = (id) => document.getElementById(id);

async function loadLabels() {
  const res = await fetch("labels.json");
  const data = await res.json();
  CLASSES = data.classes;
  $("class-list").innerHTML = CLASSES.map((c) =>
    `<div class="class-chip"><strong>${esc(c.crop)} — ${esc(c.name)}</strong>` +
    `<small>${c.healthy ? "Healthy class" : "Disease class"}</small></div>`).join("");
}

async function checkBackend() {
  await resolveApiBase();
  if (!API_BASE) { showDemo(); return; }
  try {
    const ctrl = new AbortController();
    const t = setTimeout(() => ctrl.abort(), 20000); // HF Space cold start
    const res = await fetch(API_BASE + "/health", { signal: ctrl.signal });
    clearTimeout(t);
    const health = await res.json();
    backendLive = res.ok && health.model_loaded;
    if (backendLive) { $("live-banner").hidden = false; $("demo-banner").hidden = true; }
    else showDemo();
  } catch { showDemo(); }
}
function showDemo() { backendLive = false; $("demo-banner").hidden = false; $("live-banner").hidden = true; }

/* ---- deterministic demo prediction (mirrors backend demo fallback) ---- */
async function demoPredict(file) {
  const buf = new Uint8Array(await file.arrayBuffer());
  let h = 2166136261;
  // Sample at most ~64k positions (plus length): hashing every byte of a
  // 10 MB photo blocks the main thread for no benefit in demo mode.
  const step = Math.max(1, Math.floor(buf.length / 65536));
  for (let i = 0; i < buf.length; i += step) { h ^= buf[i]; h = Math.imul(h, 16777619); }
  h ^= buf.length; h = Math.imul(h, 16777619);
  const weights = CLASSES.map((_, i) => 1 + ((h >> (i % 24)) % 7 + 7) % 7);
  const top = Math.abs(h) % CLASSES.length;
  weights[top] += 140;
  const total = weights.reduce((a, b) => a + b, 0);
  return { demo: true, probabilities: weights.map((w) => w / total) };
}

function toResult(probabilities, demo) {
  const order = probabilities.map((p, i) => [p, i]).sort((a, b) => b[0] - a[0]).slice(0, 3);
  return {
    demo,
    predictions: order.map(([p, i]) => ({
      index: i, label: CLASSES[i].id, crop: CLASSES[i].crop, crop_hi: CLASSES[i].crop_hi,
      disease: CLASSES[i].name, disease_hi: CLASSES[i].name_hi,
      healthy: CLASSES[i].healthy, confidence: Math.round(p * 10000) / 10000,
    })),
  };
}

async function predict(file) {
  if (currentSample) {
    // Bundled samples are synthetic canvas images with a known label.
    // Show that known label as a labelled demo result instead of running
    // hash-based demo prediction, which can contradict the sample name.
    const idx = CLASSES.findIndex((c) => c.id === currentSample.labelId);
    if (idx >= 0) {
      const probs = CLASSES.map((_, i) => (i === idx ? 0.7 : 0.3 / (CLASSES.length - 1)));
      const result = toResult(probs, true);
      result.sampleKnownLabel = true;
      return result;
    }
  }
  if (API_BASE) {
    // A configured backend that errors must surface an honest error —
    // never silently substitute a demo result for a real upload.
    const form = new FormData();
    form.append("file", file);
    const ctrl = new AbortController();
    const t = setTimeout(() => ctrl.abort(), 90000); // cold start + inference
    let res;
    try {
      res = await fetch(API_BASE + "/predict",
        { method: "POST", body: form, signal: ctrl.signal });
    } catch (err) {
      throw new Error(err.name === "AbortError"
        ? "The backend took too long to respond (it may be cold-starting) — please try once more."
        : "Could not reach the backend — please check your connection and try again.");
    } finally { clearTimeout(t); }
    const data = await res.json().catch(() => null);
    if (!res.ok) {
      const msg = data?.error?.message || data?.detail ||
        ("Backend error " + res.status);
      throw new Error(msg);
    }
    if (data.demo) showDemo(); // backend up but model unavailable
    return data;
  }
  const d = await demoPredict(file);
  return toResult(d.probabilities, true);
}

function render(result) {
  const top = result.predictions[0];
  // Real model has 17 outputs; "Healthy"/"PlantVillage" are not in the
  // 15-class labels.json, so fall back to the info the backend sent.
  const info = CLASSES.find((c) => c.id === top.label) || result.info || {};
  $("results-card").hidden = false;
  $("top-result").innerHTML =
    `<div class="top-name">${esc(top.crop || "Leaf")} — ${esc(top.disease || top.label)}` +
    (result.sampleKnownLabel ? ' <span class="top-hi">(demo sample — known label)</span>' : result.demo ? ' <span class="top-hi">(demo)</span>' : "") + `</div>` +
    `<div class="top-hi">${(top.confidence * 100).toFixed(1)}% confidence` +
    `${result.demo ? " (demo sample — not from the trained model)" : ""}</div>`;
  $("bars").innerHTML = result.predictions.map((p) =>
    `<div class="bar-row"><span>${esc(p.crop || "Leaf")} — ${esc(p.disease || p.label)}</span>` +
    `<strong>${(p.confidence * 100).toFixed(1)}%</strong>` +
    `<div class="bar-track"><div class="bar-fill${p.healthy ? " healthy" : ""}" ` +
    `style="width:${Math.max(2, p.confidence * 100)}%"></div></div></div>`).join("");
  const low = top.confidence < LOW_CONFIDENCE;
  $("retake").hidden = !low;
  if (low) $("retake").textContent =
    "Low confidence — please retake a close, well-lit photo of a single leaf against a plain background.";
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
  $("status").textContent = "Checking the photo…";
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
    $("status").textContent = "";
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
  $("status").textContent = file.name + " ready — press Analyze.";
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
  $("status").textContent = currentSample
    ? "Showing the known label for this demo sample…"
    : backendLive || API_BASE
      ? "Analyzing with the trained model… (the first request can take up to a minute while the backend wakes up)"
      : "Analyzing (demo mode)…";
  try {
    render(await predict(currentFile));
    $("status").textContent = "Done.";
  } catch (err) {
    $("results-card").hidden = true;
    showError(err.message);
    $("status").textContent = "No result — please see the message above.";
  } finally {
    $("spinner").hidden = true;
    btn.removeAttribute("aria-busy");
    btn.disabled = false;
  }
});

/* ---- generated sample leaves (canvas gradients, no external images) ---- */
const SAMPLES = [
  { name: "Sample: tomato early blight", labelId: "Tomato_Early_blight", seed: 6, base: ["#2e7d32", "#66bb6a"], spots: "#5d4037", n: 26 },
  { name: "Sample: potato late blight", labelId: "Potato___Late_blight", seed: 3, base: ["#33691e", "#7cb342"], spots: "#3e2723", n: 14 },
  { name: "Sample: healthy pepper", labelId: "Pepper__bell___healthy", seed: 1, base: ["#1b5e20", "#43a047"], spots: "#2e7d32", n: 0 },
];
function sampleFile(s) {
  const c = document.createElement("canvas"); c.width = c.height = 448;
  const x = c.getContext("2d");
  const g = x.createLinearGradient(0, 0, 448, 448);
  g.addColorStop(0, s.base[0]); g.addColorStop(1, s.base[1]);
  x.fillStyle = g; x.fillRect(0, 0, 448, 448);
  x.strokeStyle = "rgba(255,255,255,.35)"; x.lineWidth = 5;
  x.beginPath(); x.moveTo(224, 448); x.lineTo(224, 0); x.stroke();
  let seed = s.seed * 9973;
  const rnd = () => { seed = (seed * 1103515245 + 12345) % 2147483648; return seed / 2147483648; };
  x.fillStyle = s.spots;
  for (let i = 0; i < s.n; i++) {
    x.beginPath();
    x.arc(rnd() * 448, rnd() * 448, 6 + rnd() * 22, 0, Math.PI * 2);
    x.fill();
  }
  return new Promise((resolve) =>
    c.toBlob((blob) => resolve(new File([blob], s.name.replace(/[^a-z]+/gi, "_") + ".png",
      { type: "image/png" })), "image/png"));
}
SAMPLES.forEach((s) => {
  const b = document.createElement("button");
  b.className = "btn sample"; b.textContent = s.name;
  b.addEventListener("click", async () => { await setFile(await sampleFile(s), s); if (currentFile) $("analyze-btn").click(); });
  $("sample-row").appendChild(b);
});

loadLabels().then(checkBackend).catch(() => {
  $("class-list").textContent = "Could not load labels.json — serve this folder over HTTP (not file://).";
  showDemo();
});
