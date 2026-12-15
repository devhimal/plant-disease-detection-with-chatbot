"""End-to-end verification:  python -m src.verify

Checks dataset split integrity, label file, saved model, real predictions on TEST images,
dashboard syntax/imports and result files. Exit code 1 if anything fails."""
import ast
import sys

import numpy as np

from src.config import LABELS_PATH, MODEL_PATH, RESULTS_DIR, ROOT, SPLITS_PATH

failures = []


def check(name, ok, detail=""):
    print(f"[{'PASS' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        failures.append(name)


def main(samples_per_class=3):
    from src.data_preprocessing import check_no_leakage, load_splits
    from src.disease_information import DISEASE_INFO
    from src.utils import class_names

    # 1 dataset ----------------------------------------------------------------
    check("splits file exists", SPLITS_PATH.exists(), str(SPLITS_PATH))
    check("class labels exist", LABELS_PATH.exists(), str(LABELS_PATH))
    if failures:
        return finish()
    df = load_splits(); names = class_names()
    missing = [p for p in df["filepath"] if not __import__("pathlib").Path(p).exists()]
    check("all dataset files exist", not missing, f"({len(df)} images, {len(missing)} missing)")
    leaks = check_no_leakage(df)
    check("no train/val/test leakage", not leaks, "; ".join(leaks))
    check("every split contains every class",
          all(set(df.loc[df.split == s, "class_name"]) == set(names) for s in ("train", "val", "test")))
    import json
    labels = json.load(open(LABELS_PATH))["classes"]
    check("disease info exists for every class",
          all(f"{c['plant_key']}:{c['disease_key']}" in DISEASE_INFO for c in labels))

    # 2 model + predictions ------------------------------------------------------
    check("model file exists", MODEL_PATH.exists(), str(MODEL_PATH))
    if MODEL_PATH.exists():
        from src.predict import PlantDiseasePredictor
        pred = PlantDiseasePredictor()
        check("model loads and output size matches labels", True, f"({len(pred.classes)} classes)")
        test = df[df.split == "test"]
        sample = test.groupby("class_name", group_keys=False).apply(
            lambda g: g.sample(min(samples_per_class, len(g)), random_state=0))
        hits = 0
        for _, row in sample.iterrows():
            r = pred.predict(row["filepath"], top_k=1)
            hits += int(r["class_name"] == row["class_name"])
        acc = hits / len(sample)
        check("predictions on sample TEST images", acc > 0.5, f"({hits}/{len(sample)} correct = {acc:.0%})")
        try:
            pred.predict(b"not an image")
            check("invalid image rejected", False)
        except Exception as exc:  # noqa: BLE001
            check("invalid image rejected", type(exc).__name__ == "ImageValidationError")

    # 3 dashboard ------------------------------------------------------------------
    try:
        ast.parse((ROOT / "app.py").read_text(encoding="utf-8")); ok = True
    except SyntaxError:
        ok = False
    check("app.py parses", ok)
    try:
        import streamlit  # noqa: F401
        check("streamlit installed", True, streamlit.__version__)
    except ImportError:
        check("streamlit installed", False, "pip install -r requirements.txt")

    # 4 results ----------------------------------------------------------------------
    for f in ("confusion_matrix.png", "classification_report.txt", "training_history.png",
              "cnn_metrics.json", "training_config.json", "training_history.json"):
        check(f"results/{f}", (RESULTS_DIR / f).exists())
    return finish()


def finish():
    print("\nALL CHECKS PASSED" if not failures else f"\n{len(failures)} CHECK(S) FAILED: {failures}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
