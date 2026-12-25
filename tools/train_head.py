#!/usr/bin/env python3
"""Train classifier head on frozen MobileNetV2 features.

Candidates (selected by val accuracy, test evaluated once for the winner):
  - multinomial logistic regression (balanced class weights)
  - MLP head Dense(128, relu) -> Dropout(0.3) -> Dense(15, softmax),
    Adam lr 1e-3, categorical cross-entropy, batch 64, early stopping on
    val loss (patience 5, restore best) -- mirrors old model's head shape.
Features standardized with train-split mean/std (folded into exported
weights later). Train features include 2 augmented copies per image.
"""
import json
import pathlib

import numpy as np

ROOT = pathlib.Path(__file__).parent
OUT = ROOT / "retrain-out"
CLASSES = [
    "Pepper__bell___Bacterial_spot", "Pepper__bell___healthy",
    "Potato___Early_blight", "Potato___Late_blight", "Potato___healthy",
    "Tomato_Bacterial_spot", "Tomato_Early_blight", "Tomato_Late_blight",
    "Tomato_Leaf_Mold", "Tomato_Septoria_leaf_spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite", "Tomato__Target_Spot",
    "Tomato__Tomato_YellowLeaf__Curl_Virus", "Tomato__Tomato_mosaic_virus",
    "Tomato_healthy",
]


def metrics(y_true, y_pred):
    from sklearn.metrics import classification_report, confusion_matrix
    acc = float((y_true == y_pred).mean())
    report = classification_report(y_true, y_pred, target_names=CLASSES,
                                   digits=4, zero_division=0)
    per_class = {}
    for i, cls in enumerate(CLASSES):
        tp = int(((y_pred == i) & (y_true == i)).sum())
        fp = int(((y_pred == i) & (y_true != i)).sum())
        fn = int(((y_pred != i) & (y_true == i)).sum())
        per_class[cls] = {
            "support": int((y_true == i).sum()),
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
        }
    return acc, report, per_class, confusion_matrix(y_true, y_pred).tolist()


def main():
    Xtr, ytr = np.load(OUT / "X_train.npy"), np.load(OUT / "y_train.npy")
    Xva, yva = np.load(OUT / "X_val.npy"), np.load(OUT / "y_val.npy")
    Xte, yte = np.load(OUT / "X_test.npy"), np.load(OUT / "y_test.npy")
    print("shapes", Xtr.shape, Xva.shape, Xte.shape, flush=True)
    mean, std = Xtr.mean(0), Xtr.std(0) + 1e-6
    np.savez(OUT / "scaler.npz", mean=mean, std=std)
    Ztr, Zva, Zte = (Xtr - mean) / std, (Xva - mean) / std, (Xte - mean) / std

    results = {}

    # --- Logistic regression ---
    from sklearn.linear_model import LogisticRegression
    for C in (0.1, 1.0):
        clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
        clf.fit(Ztr, ytr)
        va = float((clf.predict(Zva) == yva).mean())
        print(f"logreg C={C} val_acc={va:.4f}", flush=True)
        results[f"logreg_C{C}"] = {"val_acc": va}
        np.savez(OUT / f"head_logreg_C{C}.npz",
                 coef=clf.coef_.astype(np.float32),
                 intercept=clf.intercept_.astype(np.float32))

    # --- MLP head Dense128 relu -> Dropout0.3 -> Dense15 softmax ---
    # Manual NumPy Adam training (Keras/JAX fit is version-broken in this VM;
    # architecture/loss/optimizer identical to the spec in the docstring).
    rng_np = np.random.default_rng(42)
    counts = np.bincount(ytr, minlength=15).astype(np.float64)
    sample_w_all = len(ytr) / (15 * counts[ytr])
    W1 = rng_np.normal(0, np.sqrt(2 / 1280), (1280, 128)).astype(np.float64)
    b1 = np.zeros(128)
    W2 = rng_np.normal(0, np.sqrt(2 / 128), (128, 15)).astype(np.float64)
    b2 = np.zeros(15)
    params = [W1, b1, W2, b2]
    m_adam = [np.zeros_like(x) for x in params]
    v_adam = [np.zeros_like(x) for x in params]
    lr, wd, batch = 1e-3, 1e-4, 64
    Ztr64, Zva64 = Ztr.astype(np.float64), Zva.astype(np.float64)

    def forward(Z, train=False):
        h_pre = Z @ params[0] + params[1]
        h = np.maximum(h_pre, 0)
        mask = None
        if train:
            mask = (rng_np.random(h.shape) >= 0.3) / 0.7
            h = h * mask
        logits = h @ params[2] + params[3]
        logits = logits - logits.max(1, keepdims=True)
        e = np.exp(logits)
        probs = e / e.sum(1, keepdims=True)
        return probs, (h_pre, h, mask)

    def val_loss_acc():
        probs, _ = forward(Zva64)
        loss = -np.log(np.clip(probs[np.arange(len(yva)), yva], 1e-12, 1)).mean()
        return float(loss), float((probs.argmax(1) == yva).mean())

    best = (1e9, None, 0)
    step = 0
    epochs_run = 0
    for epoch in range(60):
        epochs_run = epoch + 1
        order = rng_np.permutation(len(ytr))
        for s0 in range(0, len(ytr), batch):
            idx = order[s0:s0 + batch]
            Z, yb, wb = Ztr64[idx], ytr[idx], sample_w_all[idx]
            probs, (h_pre, h, mask) = forward(Z, train=True)
            dlogits = probs.copy()
            dlogits[np.arange(len(yb)), yb] -= 1
            dlogits *= (wb / wb.sum())[:, None]
            dW2 = h.T @ dlogits + wd * params[2]
            db2 = dlogits.sum(0)
            dh = (dlogits @ params[2].T) * mask * (h_pre > 0)
            dW1 = Z.T @ dh + wd * params[0]
            db1 = dh.sum(0)
            grads = [dW1, db1, dW2, db2]
            step += 1
            for i in range(4):
                m_adam[i] = 0.9 * m_adam[i] + 0.1 * grads[i]
                v_adam[i] = 0.999 * v_adam[i] + 0.001 * grads[i] ** 2
                m_hat = m_adam[i] / (1 - 0.9 ** step)
                v_hat = v_adam[i] / (1 - 0.999 ** step)
                params[i] -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        vl, va_acc = val_loss_acc()
        print(f"mlp epoch {epoch+1} val_loss={vl:.4f} val_acc={va_acc:.4f}",
              flush=True)
        if vl < best[0]:
            best = (vl, [x.copy() for x in params], epoch + 1)
        elif epoch + 1 - best[2] >= 5:
            break
    params = best[1]
    vl, va = val_loss_acc()
    print(f"mlp128 best_epoch={best[2]} val_loss={vl:.4f} val_acc={va:.4f}",
          flush=True)
    results["mlp128"] = {"val_acc": va, "epochs_run": epochs_run,
                         "best_epoch": best[2], "best_val_loss": vl}
    np.savez(OUT / "head_mlp128.npz",
             dense_kernel=params[0].astype(np.float32),
             dense_bias=params[1].astype(np.float32),
             out_kernel=params[2].astype(np.float32),
             out_bias=params[3].astype(np.float32))

    # --- Winner by val, evaluate test once ---
    winner = max(results, key=lambda k: results[k]["val_acc"])
    print("winner", winner, results[winner], flush=True)
    if winner.startswith("logreg"):
        d = np.load(OUT / f"head_{winner}.npz")
        logits = Zte @ d["coef"].T + d["intercept"]
        te_pred = logits.argmax(1)
    else:
        d = np.load(OUT / "head_mlp128.npz")
        h = np.maximum(Zte @ d["dense_kernel"] + d["dense_bias"], 0)
        te_pred = (h @ d["out_kernel"] + d["out_bias"]).argmax(1)
    acc, report, per_class, cm = metrics(yte, te_pred)
    print(f"TEST acc={acc:.4f} n={len(yte)}")
    print(report)
    out = {"candidates": results, "winner": winner,
           "test_accuracy": acc, "test_n": int(len(yte)),
           "per_class": per_class, "confusion_matrix": cm,
           "classification_report": report}
    (OUT / "head_results.json").write_text(json.dumps(out, indent=2))
    np.save(OUT / "test_pred.npy", te_pred)
    print("HEAD DONE")


if __name__ == "__main__":
    main()
