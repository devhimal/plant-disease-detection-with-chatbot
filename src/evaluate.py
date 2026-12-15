"""Evaluate the saved CNN on the held-out TEST split and compare it with the ANN.

    python -m src.evaluate
"""
import argparse
import json

import numpy as np
import pandas as pd

from src.config import MODEL_PATH, RESULTS_DIR
from src.data_preprocessing import load_splits, make_dataset
from src.utils import (choose_batch_size, class_names, compute_metrics, plot_history,
                       save_confusion_matrix, text_report)


def save_model_results(prefix, y_true, y_pred, names, title):
    metrics = compute_metrics(y_true, y_pred, names)
    with open(RESULTS_DIR / f"{prefix}_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    (RESULTS_DIR / ("classification_report.txt" if prefix == "cnn" else f"{prefix}_classification_report.txt")
     ).write_text(text_report(y_true, y_pred, names), encoding="utf-8")
    cm_name = "confusion_matrix.png" if prefix == "cnn" else f"{prefix}_confusion_matrix.png"
    save_confusion_matrix(y_true, y_pred, names, RESULTS_DIR / cm_name, title=f"{title} - confusion matrix (test set)")
    save_confusion_matrix(y_true, y_pred, names, RESULTS_DIR / cm_name.replace(".png", "_normalized.png"),
                          normalize=True, title=f"{title} - normalised confusion matrix (test set)")
    return metrics


def compare_models():
    cnn_p, ann_p = RESULTS_DIR / "cnn_metrics.json", RESULTS_DIR / "ann_metrics.json"
    if not (cnn_p.exists() and ann_p.exists()):
        print("Comparison skipped: need both cnn_metrics.json and ann_metrics.json.")
        return None
    cnn, ann = json.load(open(cnn_p)), json.load(open(ann_p))
    rows = []
    for name, m in (("CNN", cnn), ("ANN", ann)):
        rows.append({"model": name, "accuracy": m["accuracy"],
                     "precision_macro": m["macro"]["precision"], "recall_macro": m["macro"]["recall"],
                     "f1_macro": m["macro"]["f1"], "f1_weighted": m["weighted"]["f1"]})
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    import matplotlib.pyplot as plt
    metrics = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    x = np.arange(len(metrics)); w = 0.38
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - w / 2, df.loc[0, metrics], w, label="CNN", color="#2e7d32")
    ax.bar(x + w / 2, df.loc[1, metrics], w, label="ANN", color="#ef6c00")
    ax.set_xticks(x); ax.set_xticklabels(["Accuracy", "Precision", "Recall", "F1"])
    ax.set_ylim(0, 1.05); ax.set_title("CNN vs ANN on the test set (macro averages)"); ax.legend()
    ax.grid(axis="y", alpha=.3)
    fig.tight_layout(); fig.savefig(RESULTS_DIR / "model_comparison.png", dpi=150); plt.close(fig)
    print(df.round(4).to_string(index=False))
    return df


def run_evaluation(batch_size=None):
    from tensorflow import keras
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"{MODEL_PATH} not found. Train first: python -m src.train_cnn")
    names = class_names()
    class_to_idx = {n: i for i, n in enumerate(names)}
    test_df = load_splits().query("split == 'test'")
    ds = make_dataset(test_df, class_to_idx, choose_batch_size(batch_size))
    model = keras.models.load_model(MODEL_PATH, compile=False)
    probs = model.predict(ds, verbose=1)
    y_pred = probs.argmax(axis=1)
    y_true = test_df["class_name"].map(class_to_idx).values   # dataset is not shuffled -> same order
    metrics = save_model_results("cnn", y_true, y_pred, names, "CNN")
    hist_p = RESULTS_DIR / "training_history.json"
    if hist_p.exists():
        plot_history(json.load(open(hist_p)), RESULTS_DIR, title="CNN")
    print(f"\nCNN TEST RESULTS ({metrics['test_samples']} images)")
    print(f"  accuracy {metrics['accuracy']:.4f} | macro precision {metrics['macro']['precision']:.4f} | "
          f"recall {metrics['macro']['recall']:.4f} | F1 {metrics['macro']['f1']:.4f}")
    compare_models()
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch-size", type=int, default=None)
    run_evaluation(ap.parse_args().batch_size)
