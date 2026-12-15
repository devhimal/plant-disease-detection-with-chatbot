"""Feed-forward ANN baseline trained with backpropagation on extracted image features.

    python -m src.train_ann                      # hand-crafted colour/texture features (default)
    python -m src.train_ann --features mobilenet # frozen MobileNetV2 embeddings
Same train/val/test split as the CNN. The scaler is fitted on TRAIN only.
"""
import argparse
import json

import joblib
import numpy as np
from PIL import Image
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_class_weight

from src.config import ANN_MODEL_PATH, ANN_SCALER_PATH, CONFIG_DIR, IMG_SIZE, RESULTS_DIR
from src.data_preprocessing import load_splits, make_dataset
from src.evaluate import compare_models, save_model_results
from src.utils import class_names, ensure_dirs, plot_history, set_seed


def handcrafted_features(path):
    """HSV histograms (3x32) + RGB mean/std (6) + LBP texture histogram (10) + edge stats (2)."""
    from skimage.feature import local_binary_pattern
    img = Image.open(path).convert("RGB").resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    rgb = np.asarray(img, dtype=np.float32)
    hsv = np.asarray(img.convert("HSV"), dtype=np.float32)
    feats = []
    for c in range(3):
        h, _ = np.histogram(hsv[..., c], bins=32, range=(0, 255))
        feats.extend(h / h.sum())
    feats.extend(rgb.mean(axis=(0, 1)) / 255); feats.extend(rgb.std(axis=(0, 1)) / 255)
    gray = np.asarray(img.convert("L").resize((128, 128)), dtype=np.uint8)
    lbp = local_binary_pattern(gray, 8, 1, "uniform")
    h, _ = np.histogram(lbp, bins=10, range=(0, 10))
    feats.extend(h / h.sum())
    gy, gx = np.gradient(gray.astype(np.float32))
    mag = np.hypot(gx, gy)
    feats.extend([mag.mean() / 255, float((mag > 20).mean())])
    return np.asarray(feats, dtype=np.float32)


def extract(df, kind, class_to_idx, names):
    y = df["class_name"].map(class_to_idx).values
    if kind == "handcrafted":
        X = np.stack([handcrafted_features(p) for p in df["filepath"]])
    else:
        from tensorflow import keras
        base = keras.applications.MobileNetV2(include_top=False, weights="imagenet", pooling="avg",
                                              input_shape=(IMG_SIZE, IMG_SIZE, 3))
        ds = make_dataset(df, class_to_idx, 32)
        X = base.predict(ds.map(lambda x, _y: x / 127.5 - 1.0), verbose=1)
    return X, y


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--features", choices=["handcrafted", "mobilenet"], default="handcrafted")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args(argv)

    from tensorflow import keras
    L = keras.layers
    ensure_dirs(); set_seed()
    names = class_names(); class_to_idx = {n: i for i, n in enumerate(names)}
    df = load_splits()
    cache = CONFIG_DIR / f"features_{args.features}.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if list(z["paths"]) == list(df["filepath"]):
            Xall, yall = z["X"], z["y"]
            print(f"Loaded cached features from {cache}")
        else:
            cache.unlink()
    if not cache.exists():
        print(f"Extracting {args.features} features for {len(df)} images ...")
        Xall, yall = extract(df, args.features, class_to_idx, names)
        np.savez_compressed(cache, X=Xall, y=yall, paths=df["filepath"].values)
    m = {s: (df["split"] == s).values for s in ("train", "val", "test")}
    scaler = StandardScaler().fit(Xall[m["train"]])
    Xtr, Xva, Xte = (scaler.transform(Xall[m[s]]) for s in ("train", "val", "test"))
    ytr, yva, yte = yall[m["train"]], yall[m["val"]], yall[m["test"]]
    joblib.dump(scaler, ANN_SCALER_PATH)

    n = len(names)
    model = keras.Sequential([
        L.Input((Xtr.shape[1],)),
        L.Dense(256, activation="relu"), L.Dropout(0.3),
        L.Dense(128, activation="relu"), L.Dropout(0.3),
        L.Dense(n, activation="softmax")], name="plantcare_ann")
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="categorical_crossentropy", metrics=["accuracy"])
    cw = dict(enumerate(compute_class_weight("balanced", classes=np.arange(n), y=ytr)))
    onehot = lambda y: keras.utils.to_categorical(y, n)
    hist = model.fit(Xtr, onehot(ytr), validation_data=(Xva, onehot(yva)), epochs=args.epochs,
                     batch_size=args.batch_size, class_weight=cw, verbose=2,
                     callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True),
                                keras.callbacks.ModelCheckpoint(str(ANN_MODEL_PATH), monitor="val_loss", save_best_only=True)]
                     ).history
    model = keras.models.load_model(ANN_MODEL_PATH)
    y_pred = model.predict(Xte, verbose=0).argmax(axis=1)
    metrics = save_model_results("ann", yte, y_pred, names, "ANN")
    metrics["features"] = args.features
    metrics["input_dim"] = int(Xtr.shape[1])
    with open(RESULTS_DIR / "ann_metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    with open(RESULTS_DIR / "ann_training_history.json", "w") as f:
        json.dump({k: [float(x) for x in v] for k, v in hist.items()}, f)
    plot_history({k: [float(x) for x in v] for k, v in hist.items()}, RESULTS_DIR, prefix="ann_", title="ANN")
    print(f"\nANN TEST RESULTS: accuracy {metrics['accuracy']:.4f} | macro F1 {metrics['macro']['f1']:.4f}")
    compare_models()


if __name__ == "__main__":
    main()
