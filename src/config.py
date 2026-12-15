"""Central configuration: paths and constants shared by every module."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = ROOT / "dataset"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"
CONFIG_DIR = ROOT / "config"

MODEL_PATH = MODELS_DIR / "plant_disease_model.keras"
ANN_MODEL_PATH = MODELS_DIR / "ann_model.keras"
ANN_SCALER_PATH = MODELS_DIR / "ann_scaler.joblib"
CHECKPOINT_DIR = MODELS_DIR / "checkpoints"
LABELS_PATH = CONFIG_DIR / "class_labels.json"
SPLITS_PATH = CONFIG_DIR / "splits.csv"

IMG_SIZE = 224
SEED = 42
MIN_IMAGE_SIDE = 32          # smaller images are treated as invalid during dataset preparation
MAX_UPLOAD_MB = 10           # upload size limit used by the prediction module
MIN_UPLOAD_SIDE = 64
CONFIDENCE_WARNING = 60.0    # below this (%) the dashboard warns that the result is unreliable

# 70 / 15 / 15 split expressed as folds out of 20 (see data_preprocessing.assign_splits)
N_FOLDS = 20
TRAIN_FOLDS, VAL_FOLDS = 14, 3   # remaining 3 folds -> test

IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
