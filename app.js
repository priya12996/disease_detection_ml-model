"use strict";
/* Plant Disease Detection frontend.
   Labels/info come from labels.json — the same single source of truth the
   FastAPI backend reads. If no backend is configured/reachable, the UI runs
   in clearly-labelled DEMO mode with deterministic sample predictions. */

const params = new URLSearchParams(location.search);
const API_BASE = (params.get("api") || window.API_BASE_URL || "").replace(/\/$/, "");
const LOW_CONFIDENCE = 0.6;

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
    `<div class="class-chip"><strong>${c.crop} — ${c.name}</strong>` +
    `<small>${c.crop_hi} · ${c.name_hi}</small></div>`).join("");
}

async function checkBackend() {
  if (!API_BASE) { showDemo(); return; }
  try {
    const ctrl = new AbortController();
    const t = setTimeout(() => ctrl.abort(), 6000);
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
  for (const b of buf) { h ^= b; h = Math.imul(h, 16777619); }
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
    try {
      const form = new FormData();
      form.append("file", file);
      const res = await fetch(API_BASE + "/predict", { method: "POST", body: form });
      if (!res.ok) throw new Error("Backend returned " + res.status);
      const data = await res.json();
      if (data.demo) showDemo(); // backend up but model unavailable
      return data;
    } catch (err) {
      $("status").textContent = "Backend unreachable (" + err.message + ") — showing demo result.";
      showDemo();
    }
  }
  const d = await demoPredict(file);
  return toResult(d.probabilities, true);
}

function render(result) {
  const top = result.predictions[0];
  const info = CLASSES.find((c) => c.id === top.label) || {};
  $("results-card").hidden = false;
  $("top-result").innerHTML =
    `<div class="top-name">${top.crop} — ${top.disease}` +
    (result.sampleKnownLabel ? ' <span class="top-hi">(demo sample — known label)</span>' : result.demo ? ' <span class="top-hi">(demo)</span>' : "") + `</div>` +
    `<div class="top-hi">${top.crop_hi || ""} · ${top.disease_hi || ""} · ` +
    `${(top.confidence * 100).toFixed(1)}% confidence</div>`;
  $("bars").innerHTML = result.predictions.map((p) =>
    `<div class="bar-row"><span>${p.crop} — ${p.disease}</span>` +
    `<strong>${(p.confidence * 100).toFixed(1)}%</strong>` +
    `<div class="bar-track"><div class="bar-fill${p.healthy ? " healthy" : ""}" ` +
    `style="width:${Math.max(2, p.confidence * 100)}%"></div></div></div>`).join("");
  const low = top.confidence < LOW_CONFIDENCE;
  $("retake").hidden = !low;
  if (low) $("retake").textContent =
    "Confidence kam hai — ek patti ki paas se, achhi roshni me, saade background par dobara photo lein. " +
    "(Low confidence: retake a close, well-lit photo of a single leaf.)";
  const cards = [["Symptoms · लक्षण", info.symptoms],
                 ["Treatment · उपचार", info.treatment],
                 ["Prevention · रोकथाम", info.prevention]];
  $("info-cards").innerHTML = `<div class="info-grid">` + cards
    .filter(([, v]) => v)
    .map(([h, v]) => `<div class="info-card"><h3>${h}</h3><p>${v}</p></div>`).join("") + `</div>`;
  $("results-card").scrollIntoView({ behavior: "smooth", block: "nearest" });
}

/* ---- upload handling ---- */
function setFile(file, sample = null) {
  if (!file) return;
  currentSample = sample;
  if (!file.type.startsWith("image/")) { $("status").textContent = "Please choose an image file."; return; }
  currentFile = file;
  const url = URL.createObjectURL(file);
  const img = $("preview");
  img.src = url; img.hidden = false;
  $("analyze-btn").disabled = false;
  $("status").textContent = file.name + " ready — press Analyze.";
}

const dz = $("dropzone");
dz.addEventListener("click", () => $("file-input").click());
dz.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") $("file-input").click(); });
["dragover", "dragenter"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.add("drag"); }));
["dragleave", "drop"].forEach((ev) => dz.addEventListener(ev, (e) => { e.preventDefault(); dz.classList.remove("drag"); }));
dz.addEventListener("drop", (e) => setFile(e.dataTransfer.files[0]));
$("file-input").addEventListener("change", (e) => setFile(e.target.files[0]));
$("camera-input").addEventListener("change", (e) => setFile(e.target.files[0]));

$("analyze-btn").addEventListener("click", async () => {
  if (!currentFile) return;
  $("analyze-btn").disabled = true;
  $("status").textContent = backendLive ? "Analyzing with trained model…" : "Analyzing (demo mode)…";
  try { render(await predict(currentFile)); $("status").textContent = "Done."; }
  catch (err) { $("status").textContent = "Error: " + err.message; }
  $("analyze-btn").disabled = false;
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
  b.addEventListener("click", async () => { setFile(await sampleFile(s), s); $("analyze-btn").click(); });
  $("sample-row").appendChild(b);
});

loadLabels().then(checkBackend).catch(() => {
  $("class-list").textContent = "Could not load labels.json — serve this folder over HTTP (not file://).";
  showDemo();
});
