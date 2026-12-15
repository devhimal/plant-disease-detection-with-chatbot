"""Dataset discovery, validation, leakage-safe 70/15/15 splitting and tf.data pipelines.

Usage:
    python -m src.data_preprocessing --dataset-dir dataset

The original dataset is only READ. Outputs: config/class_labels.json, config/splits.csv,
results/dataset_summary.json and results/corrupted_images.txt.
"""
import argparse
import hashlib
import io
import json
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

from src.config import (CONFIG_DIR, DATASET_DIR, IMAGE_EXTS, IMG_SIZE, LABELS_PATH, MIN_IMAGE_SIDE,
                        N_FOLDS, RESULTS_DIR, ROOT, SEED, SPLITS_PATH, TRAIN_FOLDS, VAL_FOLDS)
from src.disease_information import (PLANT_LABELS, detect_plant, disease_display_name,
                                     disease_key_from_folder)
from src.utils import ensure_dirs

# Augmented PlantVillage variants (flips / rotations) of one leaf must share a split.
_AUG_SUFFIX = re.compile(r"([_\- ]?(flip(lr|tb|h|v)?|mirror|rot(ate)?\d*|\d{1,3}deg|copy|\(\d+\)))+$",
                         re.IGNORECASE)


def group_key(path):
    stem = Path(path).stem.lower()
    return _AUG_SUFFIX.sub("", stem)


def _stored(path):
    p = Path(path).resolve()
    try:
        return p.relative_to(ROOT).as_posix()
    except ValueError:
        return p.as_posix()


def resolve_path(stored):
    p = Path(stored)
    return p if p.is_absolute() else ROOT / p


# --------------------------------------------------------------- discovery
def discover_classes(dataset_dir):
    """Return {class_folder_name: [dirs]} for tomato / potato / corn class folders."""
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.exists():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")
    classes = defaultdict(list)
    for root, _dirs, files in os.walk(dataset_dir):
        name = os.path.basename(root)
        if detect_plant(name) and any(Path(f).suffix.lower() in IMAGE_EXTS for f in files):
            classes[name].append(Path(root))
    return dict(sorted(classes.items()))


def check_image_bytes(data):
    """Validate image bytes. Returns (ok, reason)."""
    try:
        with Image.open(io.BytesIO(data)) as im:
            im.verify()
        with Image.open(io.BytesIO(data)) as im:
            im.load()
            w, h = im.size
            im.convert("RGB")
        if min(w, h) < MIN_IMAGE_SIDE:
            return False, f"too small ({w}x{h})"
        return True, ""
    except Exception as exc:  # noqa: BLE001 - any decode failure means invalid
        return False, f"{type(exc).__name__}: {exc}"


def build_manifest(dataset_dir, limit_per_class=None):
    classes = discover_classes(dataset_dir)
    if not classes:
        raise RuntimeError(
            f"No Tomato / Potato / Corn class folders with images found under {dataset_dir}.\n"
            "Place the PlantVillage dataset inside the dataset/ folder (class sub-folders such as "
            "'Tomato___Early_blight').")
    rows, corrupted, duplicates = [], [], 0
    seen_hash = {}
    for cname, dirs in classes.items():
        files = sorted(f for d in dirs for f in d.iterdir() if f.suffix.lower() in IMAGE_EXTS)
        if limit_per_class:
            rng = np.random.RandomState(SEED)
            files = [files[i] for i in sorted(rng.permutation(len(files))[:limit_per_class])]
        print(f"  {cname}: validating {len(files)} images", flush=True)
        plant = detect_plant(cname)
        dkey = disease_key_from_folder(cname)
        for i, f in enumerate(files, 1):
            data = f.read_bytes()
            ok, reason = check_image_bytes(data)
            if not ok:
                corrupted.append(f"{f}\t{reason}")
                continue
            digest = hashlib.md5(data).hexdigest()
            if digest in seen_hash:       # exact duplicate (e.g. same file in train/ and valid/)
                duplicates += 1
                continue
            seen_hash[digest] = str(f)
            rows.append({"path": _stored(f), "class_name": cname, "plant": plant,
                         "disease_key": dkey, "group": f"{cname}|{group_key(f)}"})
    df = pd.DataFrame(rows)
    return df, corrupted, duplicates


# --------------------------------------------------------------- splitting
def assign_splits(df):
    """70/15/15, stratified by class, grouped so augmented copies never straddle splits."""
    df = df.copy()
    y = df["class_name"].values
    groups = df["group"].values
    min_groups = df.groupby("class_name")["group"].nunique().min()
    if min_groups >= N_FOLDS:
        sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
        fold = np.zeros(len(df), dtype=int)
        for k, (_, idx) in enumerate(sgkf.split(np.zeros(len(df)), y, groups)):
            fold[idx] = k
        df["split"] = np.where(fold < TRAIN_FOLDS, "train",
                               np.where(fold < TRAIN_FOLDS + VAL_FOLDS, "val", "test"))
    else:
        print(f"WARNING: a class has only {min_groups} distinct image groups (< {N_FOLDS}); "
              "falling back to a plain stratified split without group protection.")
        idx = np.arange(len(df))
        tr, rest = train_test_split(idx, test_size=0.30, stratify=y, random_state=SEED)
        va, te = train_test_split(rest, test_size=0.50, stratify=y[rest], random_state=SEED)
        df["split"] = "train"
        df.loc[df.index[va], "split"] = "val"
        df.loc[df.index[te], "split"] = "test"
    return df


def check_no_leakage(df):
    """Raise if any file or image group appears in more than one split."""
    problems = []
    for col in ("path", "group"):
        sets = {s: set(df.loc[df.split == s, col]) for s in ("train", "val", "test")}
        for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
            overlap = sets[a] & sets[b]
            if overlap:
                problems.append(f"{len(overlap)} shared {col} values between {a} and {b}")
    return problems


def save_labels(class_folders):
    classes = []
    for i, folder in enumerate(class_folders):
        plant, key = detect_plant(folder), disease_key_from_folder(folder)
        classes.append({"index": i, "folder": folder, "plant": PLANT_LABELS[plant],
                        "plant_key": plant, "disease_key": key,
                        "disease_name": disease_display_name(key), "healthy": key == "healthy"})
    payload = {"image_size": IMG_SIZE, "num_classes": len(classes), "classes": classes,
               "preprocessing": "images are resized to 224x224 RGB with pixel values 0-255; "
                                "rescaling/normalisation is a layer inside the saved model"}
    with open(LABELS_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return classes


def load_splits():
    if not SPLITS_PATH.exists():
        raise FileNotFoundError(f"{SPLITS_PATH} not found. Run `python -m src.data_preprocessing` first.")
    df = pd.read_csv(SPLITS_PATH)
    df["filepath"] = df["path"].map(lambda p: str(resolve_path(p)))
    return df


# --------------------------------------------------------------- tf.data
def build_augmentation():
    from tensorflow import keras
    L = keras.layers
    return keras.Sequential([
        L.RandomFlip("horizontal_and_vertical"),
        L.RandomRotation(0.08),
        L.RandomZoom(0.1),
        L.RandomContrast(0.1),
        L.RandomBrightness(0.1, value_range=(0, 255)),
    ], name="augmentation")


def make_dataset(df, class_to_idx, batch_size, training=False):
    """Images are float32 in [0, 255] (the model rescales internally). Augmentation: training only."""
    import tensorflow as tf
    paths = df["filepath"].astype(str).values
    labels = df["class_name"].map(class_to_idx).values.astype("int32")
    n = len(class_to_idx)

    def load(path, label):
        img = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
        img.set_shape([None, None, 3])
        img = tf.image.resize(img, (IMG_SIZE, IMG_SIZE))
        return img, tf.one_hot(label, n)

    ds = tf.data.Dataset.from_tensor_slices((paths, labels))
    if training:
        ds = ds.shuffle(len(paths), seed=SEED, reshuffle_each_iteration=True)
    ds = ds.map(load, num_parallel_calls=tf.data.AUTOTUNE).batch(batch_size)
    if training:
        aug = build_augmentation()
        ds = ds.map(lambda x, y: (aug(x, training=True), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.prefetch(tf.data.AUTOTUNE)


# --------------------------------------------------------------- CLI
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-dir", default=str(DATASET_DIR))
    ap.add_argument("--limit-per-class", type=int, default=None,
                    help="Use at most N images per class (quick experiments on weak hardware only).")
    args = ap.parse_args(argv)
    ensure_dirs()

    print(f"Scanning {args.dataset_dir} ...")
    df, corrupted, duplicates = build_manifest(args.dataset_dir, args.limit_per_class)
    df = assign_splits(df)
    problems = check_no_leakage(df)
    if problems:
        sys.exit("DATA LEAKAGE DETECTED: " + "; ".join(problems))

    class_folders = sorted(df["class_name"].unique())
    classes = save_labels(class_folders)
    class_to_idx = {c["folder"]: c["index"] for c in classes}
    df["label"] = df["class_name"].map(class_to_idx)
    df.to_csv(SPLITS_PATH, index=False)
    (RESULTS_DIR / "corrupted_images.txt").write_text("\n".join(corrupted), encoding="utf-8")

    dist = df.pivot_table(index="class_name", columns="split", values="path", aggfunc="count",
                          fill_value=0)[["train", "val", "test"]]
    dist["total"] = dist.sum(axis=1)
    summary = {"dataset_dir": str(args.dataset_dir), "total_images": int(len(df)),
               "num_classes": len(classes), "corrupted_or_invalid_removed": len(corrupted),
               "exact_duplicates_removed": duplicates,
               "split_counts": df["split"].value_counts().to_dict(),
               "per_class": dist.to_dict(orient="index"),
               "limit_per_class": args.limit_per_class}
    with open(RESULTS_DIR / "dataset_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=int)

    print("\nClass distribution (train / val / test):")
    print(dist.to_string())
    print(f"\nTotal valid images : {len(df)}")
    print(f"Invalid removed    : {len(corrupted)} (see results/corrupted_images.txt)")
    print(f"Duplicates removed : {duplicates}")
    print(f"Split              : {df['split'].value_counts().to_dict()}")
    print("Leakage check      : PASSED (no shared files or image groups across splits)")
    print(f"Saved {LABELS_PATH.relative_to(ROOT)} and {SPLITS_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
