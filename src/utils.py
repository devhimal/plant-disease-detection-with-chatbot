"""Shared helpers: hardware detection, labels, metrics and plotting."""
import json
import os
import platform
import random

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)

from src.config import (CHECKPOINT_DIR, CONFIG_DIR, LABELS_PATH, MODELS_DIR, RESULTS_DIR, SEED)


def ensure_dirs():
    for d in (MODELS_DIR, RESULTS_DIR, CONFIG_DIR, CHECKPOINT_DIR):
        d.mkdir(parents=True, exist_ok=True)


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.keras.utils.set_random_seed(seed)
    except ImportError:
        pass


def get_ram_gb():
    try:
        import psutil
        return psutil.virtual_memory().total / 1e9
    except ImportError:
        pass
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except (ValueError, OSError, AttributeError):
        return None


def hardware_summary():
    gpus = []
    try:
        import tensorflow as tf
        gpus = [g.name for g in tf.config.list_physical_devices("GPU")]
    except ImportError:
        pass
    ram = get_ram_gb()
    return {"platform": platform.platform(), "cpu_count": os.cpu_count(),
            "ram_gb": round(ram, 1) if ram else None, "gpus": gpus}


def choose_batch_size(requested=None):
    """Pick a batch size from available hardware unless the user supplied one."""
    if requested:
        return requested
    hw = hardware_summary()
    if hw["gpus"]:
        return 32
    ram = hw["ram_gb"] or 0
    return 32 if ram >= 8 else 16


# ---------------------------------------------------------------- labels
def load_labels():
    if not LABELS_PATH.exists():
        raise FileNotFoundError(
            f"{LABELS_PATH} not found. Run `python -m src.data_preprocessing` first.")
    with open(LABELS_PATH, encoding="utf-8") as f:
        data = json.load(f)
    data["classes"] = sorted(data["classes"], key=lambda c: c["index"])
    return data


def class_names():
    return [c["folder"] for c in load_labels()["classes"]]


# ---------------------------------------------------------------- metrics
def compute_metrics(y_true, y_pred, names):
    labels = list(range(len(names)))
    out = {"accuracy": float(accuracy_score(y_true, y_pred)), "test_samples": int(len(y_true))}
    for avg in ("macro", "weighted"):
        p, r, f, _ = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average=avg, zero_division=0)
        out[avg] = {"precision": float(p), "recall": float(r), "f1": float(f)}
    p, r, f, s = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0)
    out["per_class"] = {names[i]: {"precision": float(p[i]), "recall": float(r[i]),
                                   "f1": float(f[i]), "support": int(s[i])} for i in labels}
    return out


def text_report(y_true, y_pred, names):
    return classification_report(y_true, y_pred, labels=list(range(len(names))),
                                 target_names=names, digits=4, zero_division=0)


def save_confusion_matrix(y_true, y_pred, names, path, normalize=False, title=""):
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(names)))).astype(float)
    if normalize:
        cm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    n = len(names)
    fig, ax = plt.subplots(figsize=(max(8, n * 0.8), max(7, n * 0.7)))
    im = ax.imshow(cm, cmap="Greens")
    ax.set_xticks(range(n)); ax.set_yticks(range(n))
    ax.set_xticklabels(names, rotation=90, fontsize=7)
    ax.set_yticklabels(names, fontsize=7)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title(title or "Confusion matrix")
    thr = cm.max() / 2 if cm.max() else 0.5
    for i in range(n):
        for j in range(n):
            if cm[i, j] > 0:
                txt = f"{cm[i, j]:.2f}" if normalize else f"{int(cm[i, j])}"
                ax.text(j, i, txt, ha="center", va="center", fontsize=6,
                        color="white" if cm[i, j] > thr else "black")
    fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_history(history, out_dir, prefix="", title="", marker_epoch=None):
    """Save combined, accuracy-only and loss-only training curves."""
    out_dir.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["loss"]) + 1)

    def panel(ax, key, label):
        ax.plot(epochs, history[key], label=f"Training {label}")
        ax.plot(epochs, history[f"val_{key}"], label=f"Validation {label}")
        if marker_epoch:
            ax.axvline(marker_epoch + 0.5, color="gray", ls="--", lw=1, label="Fine-tuning starts")
        ax.set_xlabel("Epoch"); ax.set_ylabel(label); ax.grid(alpha=.3); ax.legend()
        ax.set_title(f"{title} {label}".strip())

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    panel(axes[0], "accuracy", "accuracy"); panel(axes[1], "loss", "loss")
    fig.tight_layout(); fig.savefig(out_dir / f"{prefix}training_history.png", dpi=150); plt.close(fig)
    for key in ("accuracy", "loss"):
        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        panel(ax, key, key)
        fig.tight_layout(); fig.savefig(out_dir / f"{prefix}training_{key}.png", dpi=150); plt.close(fig)
