"""Train the CNN (MobileNetV2 transfer learning by default, or a custom CNN).

    python -m src.train_cnn                       # recommended
    python -m src.train_cnn --arch custom         # CNN trained from scratch
Trains with backpropagation (Adam) + categorical cross-entropy on the TRAIN split, uses the
VALIDATION split for early stopping / checkpointing. The test split is never touched here
(evaluation runs afterwards in src.evaluate).
"""
import argparse
import json
import shutil
import time

import numpy as np
from sklearn.utils.class_weight import compute_class_weight

from src.config import CHECKPOINT_DIR, IMG_SIZE, MODEL_PATH, RESULTS_DIR, SEED
from src.data_preprocessing import load_splits, make_dataset
from src.utils import (choose_batch_size, class_names, ensure_dirs, hardware_summary, plot_history,
                       set_seed)


def merge_histories(*hists):
    out = {}
    for h in hists:
        for k, v in h.items():
            out.setdefault(k, []).extend(float(x) for x in v)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arch", choices=["mobilenetv2", "custom"], default="mobilenetv2")
    ap.add_argument("--epochs", type=int, default=None,
                    help="max epochs (head phase for mobilenetv2; default 8, custom default 40)")
    ap.add_argument("--finetune-epochs", type=int, default=8, help="mobilenetv2 fine-tuning epochs (0 = skip)")
    ap.add_argument("--batch-size", type=int, default=None, help="default: chosen from RAM/GPU")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--no-class-weights", action="store_true")
    ap.add_argument("--skip-eval", action="store_true", help="do not run src.evaluate afterwards")
    args = ap.parse_args(argv)

    import tensorflow as tf
    from tensorflow import keras
    from src.models import build_custom_cnn, build_mobilenetv2, compile_model, unfreeze_top_layers

    ensure_dirs(); set_seed()
    hw = hardware_summary()
    batch = choose_batch_size(args.batch_size)
    print(f"Hardware: {hw}\nBatch size: {batch}")

    names = class_names()
    class_to_idx = {n: i for i, n in enumerate(names)}
    df = load_splits()
    train_df, val_df = df[df.split == "train"], df[df.split == "val"]
    print(f"Train {len(train_df)} | Val {len(val_df)} | classes {len(names)}  (test split NOT used)")

    train_ds = make_dataset(train_df, class_to_idx, batch, training=True)
    val_ds = make_dataset(val_df, class_to_idx, batch)

    y_train = train_df["class_name"].map(class_to_idx).values
    cw = None
    if not args.no_class_weights:
        w = compute_class_weight("balanced", classes=np.arange(len(names)), y=y_train)
        cw = {i: float(x) for i, x in enumerate(w)}

    builder = build_mobilenetv2 if args.arch == "mobilenetv2" else build_custom_cnn
    model, base, pretrained = builder(len(names))
    model.summary()

    def callbacks(tag, patience):
        return [keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience,
                                              restore_best_weights=True, verbose=1),
                keras.callbacks.ModelCheckpoint(str(CHECKPOINT_DIR / f"{tag}_best.keras"),
                                                monitor="val_loss", save_best_only=True, verbose=1),
                keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=1)]

    t0 = time.time()
    phases, histories = [], []
    epochs1 = args.epochs or (8 if args.arch == "mobilenetv2" else 40)
    compile_model(model, args.lr)
    print(f"\n=== Phase 1: {'training classification head' if pretrained else 'full training'} ===")
    h1 = model.fit(train_ds, validation_data=val_ds, epochs=epochs1, class_weight=cw,
                   callbacks=callbacks("phase1", 3 if pretrained else 6)).history
    histories.append(h1); phases.append(("phase1", min(h1["val_loss"])))
    n_phase1 = len(h1["loss"])

    if pretrained and args.finetune_epochs > 0:
        print("\n=== Phase 2: fine-tuning top MobileNetV2 layers (low learning rate) ===")
        unfreeze_top_layers(base, 40)
        compile_model(model, 1e-5)
        h2 = model.fit(train_ds, validation_data=val_ds, epochs=args.finetune_epochs, class_weight=cw,
                       callbacks=callbacks("phase2", 3)).history
        histories.append(h2); phases.append(("phase2", min(h2["val_loss"])))

    best_tag, best_val_loss = min(phases, key=lambda p: p[1])
    shutil.copy(CHECKPOINT_DIR / f"{best_tag}_best.keras", MODEL_PATH)
    history = merge_histories(*histories)
    minutes = (time.time() - t0) / 60

    best_epoch = int(np.argmin(history["val_loss"]))
    cfg = {"architecture": args.arch, "pretrained_imagenet_weights": pretrained,
           "image_size": IMG_SIZE, "batch_size": batch, "optimizer": "Adam",
           "loss": "categorical_crossentropy", "initial_learning_rate": args.lr,
           "finetune_learning_rate": 1e-5 if len(histories) > 1 else None,
           "max_epochs_phase1": epochs1, "finetune_epochs": args.finetune_epochs,
           "epochs_run": len(history["loss"]), "class_weights": cw is not None,
           "augmentation": "train only: flips, rotation 0.08, zoom 0.1, contrast 0.1, brightness 0.1",
           "seed": SEED, "num_classes": len(names),
           "samples": {"train": len(train_df), "val": len(val_df),
                       "test": int((df.split == 'test').sum())},
           "best_checkpoint_phase": best_tag, "best_val_loss": best_val_loss,
           "val_accuracy_at_best_val_loss": history["val_accuracy"][best_epoch],
           "train_minutes": round(minutes, 1), "hardware": hw,
           "tensorflow_version": tf.__version__, "model_path": str(MODEL_PATH)}
    with open(RESULTS_DIR / "training_history.json", "w") as f:
        json.dump(history, f, indent=2)
    with open(RESULTS_DIR / "training_config.json", "w") as f:
        json.dump(cfg, f, indent=2)
    plot_history(history, RESULTS_DIR, title="CNN",
                 marker_epoch=n_phase1 if len(histories) > 1 else None)
    print(f"\nTraining finished in {minutes:.1f} min. Best model ({best_tag}) saved to {MODEL_PATH}")

    if not args.skip_eval:
        from src.evaluate import run_evaluation
        run_evaluation(batch_size=batch)


if __name__ == "__main__":
    main()
