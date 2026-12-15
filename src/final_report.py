"""Build results/final_report.md from the REAL result files:  python -m src.final_report"""
import json
import sys

from src.config import MODEL_PATH, RESULTS_DIR


def load(name):
    p = RESULTS_DIR / name
    if not p.exists():
        sys.exit(f"Missing {p}. Run preprocessing, training and evaluation first.")
    return json.load(open(p))


def main():
    ds, cfg, cnn = load("dataset_summary.json"), load("training_config.json"), load("cnn_metrics.json")
    hist = load("training_history.json")
    ann_p = RESULTS_DIR / "ann_metrics.json"
    ann = json.load(open(ann_p)) if ann_p.exists() else None
    L = ["# Plant Disease Detection - Final Report", "",
         "_Generated automatically from the saved result files; no numbers are hand-written._", "",
         "## Dataset", f"- Valid images: **{ds['total_images']}** in **{ds['num_classes']}** classes",
         f"- Invalid/corrupted removed: {ds['corrupted_or_invalid_removed']}; exact duplicates removed: {ds['exact_duplicates_removed']}",
         f"- Split: {ds['split_counts']}", "", "| Class | Train | Val | Test | Total |", "|---|---:|---:|---:|---:|"]
    for c, v in ds["per_class"].items():
        L.append(f"| {c} | {v['train']} | {v['val']} | {v['test']} | {v['total']} |")
    best = min(range(len(hist["val_loss"])), key=lambda i: hist["val_loss"][i])
    L += ["", "## Training", f"- Architecture: {cfg['architecture']} (ImageNet weights: {cfg['pretrained_imagenet_weights']})",
          f"- Batch size {cfg['batch_size']}, optimizer {cfg['optimizer']}, loss {cfg['loss']}, epochs run {cfg['epochs_run']}",
          f"- Hardware: {cfg['hardware']}; training time {cfg['train_minutes']} min; TensorFlow {cfg['tensorflow_version']}",
          f"- Best epoch {best + 1}: train acc {hist['accuracy'][best]:.4f}, val acc {hist['val_accuracy'][best]:.4f}, val loss {hist['val_loss'][best]:.4f}",
          "", "## CNN test results (held-out test split)",
          f"- Test images: {cnn['test_samples']}", f"- Accuracy: **{cnn['accuracy']:.4f}**",
          f"- Macro precision / recall / F1: {cnn['macro']['precision']:.4f} / {cnn['macro']['recall']:.4f} / {cnn['macro']['f1']:.4f}",
          f"- Weighted precision / recall / F1: {cnn['weighted']['precision']:.4f} / {cnn['weighted']['recall']:.4f} / {cnn['weighted']['f1']:.4f}",
          "", "## CNN vs ANN"]
    if ann:
        L += ["| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |", "|---|---:|---:|---:|---:|",
              f"| CNN | {cnn['accuracy']:.4f} | {cnn['macro']['precision']:.4f} | {cnn['macro']['recall']:.4f} | {cnn['macro']['f1']:.4f} |",
              f"| ANN ({ann.get('features', '?')} features) | {ann['accuracy']:.4f} | {ann['macro']['precision']:.4f} | {ann['macro']['recall']:.4f} | {ann['macro']['f1']:.4f} |"]
    else:
        L.append("ANN has not been trained yet (`python -m src.train_ann`).")
    L += ["", "## Files", f"- Model: `{MODEL_PATH}`", "- Labels: `config/class_labels.json`",
          "- Plots/reports: `results/`", "", "## Run the application", "```bash\nstreamlit run app.py\n```"]
    out = RESULTS_DIR / "final_report.md"
    out.write_text("\n".join(L), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
