"""CLI prediction for a single leaf image.

Uses labels.json (single source of truth). Verified 17 Dec 2026: the
shipped best_model.h5 has 17 outputs (Dense units=17), so the legacy
17-line order in labels.json ("legacy_labels_17") is the correct mapping
for this model; the 15-class list applies only to a retrained model.
Preprocessing matches train_model.py: resize 224x224, rescale 1/255.

Usage: python predict.py [image_path]   (default: test_leaf.jpg)
Requires TensorFlow: pip install -r requirements.txt
"""

import json
import sys
from pathlib import Path

BASE = Path(__file__).resolve().parent


def load_labels():
    with open(BASE / "labels.json", encoding="utf-8") as f:
        data = json.load(f)
    return [c["id"] for c in data["classes"]], data.get("legacy_labels_17", [])


def predict_disease(img_path, model_path=BASE / "best_model.h5"):
    import numpy as np
    import tensorflow as tf
    from tensorflow.keras.preprocessing import image

    labels, legacy = load_labels()
    model = tf.keras.models.load_model(str(model_path))
    img = image.load_img(img_path, target_size=(224, 224))
    img_array = np.expand_dims(image.img_to_array(img), axis=0) / 255.0
    predictions = model.predict(img_array, verbose=0)[0]
    if len(predictions) == len(legacy) and len(predictions) != len(labels):
        labels = legacy  # model trained with stray folders; see labels.json
    if len(predictions) != len(labels):
        raise ValueError(
            f"Model output width {len(predictions)} does not match "
            f"{len(labels)} labels; refusing to guess."
        )
    top = np.argsort(predictions)[::-1][:3]
    return [(labels[i], float(predictions[i])) for i in top]


if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else "test_leaf.jpg"
    for label, conf in predict_disease(path):
        print(f"{label}: {conf:.2%}")
