#!/usr/bin/env python3
"""Extract frozen MobileNetV2 GAP features via ONNX Runtime (fast CPU path).
Splits from retrain-out/split_*.json (stratified seed 42, 70/15/15).
Train gets 2 augmented copies per image; val/test originals only.
Preprocessing: bilinear resize 224x224, pixels/255 (graph scales to [-1,1]).
"""
import io
import json
import pathlib
import random
import time

import numpy as np
import onnxruntime as ort
import pyarrow.parquet as pq
from PIL import Image, ImageEnhance

ROOT = pathlib.Path(__file__).parent
OUT = ROOT / "retrain-out"
SEED = 42


def load_image(img_bytes, augment_seed=None):
    img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    if augment_seed is not None:
        r = random.Random(augment_seed)
        if r.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        if r.random() < 0.5:
            img = img.transpose(Image.FLIP_TOP_BOTTOM)
        img = img.rotate(r.uniform(-25, 25), resample=Image.BILINEAR,
                         fillcolor=(0, 0, 0))
        w, h = img.size
        frac = r.uniform(0.8, 1.0)
        cw, ch = int(w * frac), int(h * frac)
        x0 = r.randint(0, w - cw)
        y0 = r.randint(0, h - ch)
        img = img.crop((x0, y0, x0 + cw, y0 + ch))
        img = ImageEnhance.Brightness(img).enhance(r.uniform(0.8, 1.2))
        img = ImageEnhance.Contrast(img).enhance(r.uniform(0.8, 1.2))
    img = img.resize((224, 224), Image.BILINEAR)
    return np.asarray(img, dtype=np.float32) / 255.0


def main():
    table = pq.read_table(ROOT / "plantvillage.parquet",
                          columns=["image", "caption"])
    images = table.column("image").to_pylist()
    image_bytes = [im["bytes"] for im in images]
    image_paths = [im.get("path") or "" for im in images]
    print("images", len(image_bytes), flush=True)

    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.inter_op_num_threads = 1
    session = ort.InferenceSession(
        str(ROOT / "extractor_fp32.onnx"), so,
        providers=["CPUExecutionProvider"])

    for name, copies in [("train", 2), ("val", 0), ("test", 0)]:
        items = json.loads((OUT / f"split_{name}.json").read_text())
        jobs = []
        for i, (idx, y) in enumerate(items):
            jobs.append((idx, y, None))
            for c in range(copies):
                jobs.append((idx, y, SEED * 100000 + i * 10 + c))
        X = np.zeros((len(jobs), 1280), dtype=np.float32)
        batch = 32
        t0 = time.time()
        for s in range(0, len(jobs), batch):
            chunk = jobs[s:s + batch]
            arr = np.stack([load_image(image_bytes[idx], a)
                            for idx, _, a in chunk])
            arr = np.transpose(arr, (0, 3, 1, 2))
            X[s:s + len(chunk)] = session.run(None, {"input": arr})[0]
            if (s // batch) % 100 == 0:
                print(f"{name} {s}/{len(jobs)} {time.time()-t0:.0f}s",
                      flush=True)
        np.save(OUT / f"X_{name}.npy", X)
        np.save(OUT / f"y_{name}.npy", np.array([j[1] for j in jobs]))
        (OUT / f"paths_{name}.json").write_text(
            json.dumps([image_paths[j[0]] for j in jobs]))
        (OUT / f"indices_{name}.json").write_text(
            json.dumps([j[0] for j in jobs]))
        print(f"{name} done {len(jobs)} in {time.time()-t0:.0f}s", flush=True)
    print("FEATURES DONE")


if __name__ == "__main__":
    main()
