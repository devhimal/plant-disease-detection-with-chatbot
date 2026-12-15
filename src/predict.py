"""Reusable prediction module.

    from src.predict import predict_image
    result = predict_image("leaf.jpg")      # path, bytes, file-like or Streamlit UploadedFile
    result["plant"], result["disease"], result["confidence"]

CLI:  python -m src.predict path/to/leaf.jpg
"""
import functools
import io
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from src.config import (CONFIDENCE_WARNING, IMG_SIZE, LABELS_PATH, MAX_UPLOAD_MB, MIN_UPLOAD_SIDE,
                        MODEL_PATH)
from src.disease_information import get_disease_info


class ImageValidationError(ValueError):
    """The supplied file is not a usable JPG/PNG leaf image."""


class ModelNotAvailableError(RuntimeError):
    """The trained model or class-label file is missing or inconsistent."""


def model_available():
    return MODEL_PATH.exists() and LABELS_PATH.exists()


def _read_bytes(src):
    if isinstance(src, (str, Path)):
        return Path(src).read_bytes()
    if isinstance(src, (bytes, bytearray)):
        return bytes(src)
    if hasattr(src, "getvalue"):
        return src.getvalue()
    if hasattr(src, "read"):
        if hasattr(src, "seek"):
            src.seek(0)
        return src.read()
    raise ImageValidationError("Unsupported image input type.")


def validate_image(src):
    """Return a validated RGB PIL image or raise ImageValidationError."""
    try:
        data = _read_bytes(src)
    except OSError as exc:
        raise ImageValidationError(f"Could not read the file: {exc}") from exc
    if not data:
        raise ImageValidationError("The file is empty.")
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise ImageValidationError(f"The file is larger than {MAX_UPLOAD_MB} MB.")
    try:
        with Image.open(io.BytesIO(data)) as im:
            fmt = im.format
            im.verify()
        if fmt not in ("JPEG", "PNG"):
            raise ImageValidationError(f"Unsupported format '{fmt}'. Please upload a JPG, JPEG or PNG image.")
        img = Image.open(io.BytesIO(data))
        img.load()
    except ImageValidationError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise ImageValidationError("The file is not a valid or readable image.") from exc
    img = ImageOps.exif_transpose(img)
    if img.mode in ("RGBA", "LA", "P"):
        rgba = img.convert("RGBA")
        bg = Image.new("RGB", rgba.size, (255, 255, 255))
        bg.paste(rgba, mask=rgba.split()[-1])
        img = bg
    else:
        img = img.convert("RGB")
    if min(img.size) < MIN_UPLOAD_SIDE:
        raise ImageValidationError(f"The image is too small ({img.size[0]}x{img.size[1]}). "
                                   f"Minimum side is {MIN_UPLOAD_SIDE}px.")
    return img


class PlantDiseasePredictor:
    def __init__(self, model_path=MODEL_PATH, labels_path=LABELS_PATH):
        if not Path(model_path).exists():
            raise ModelNotAvailableError(
                f"Trained model not found at {model_path}. Train it first: python -m src.train_cnn")
        if not Path(labels_path).exists():
            raise ModelNotAvailableError(
                f"Class labels not found at {labels_path}. Run: python -m src.data_preprocessing")
        import tensorflow as tf
        self._tf = tf
        self.model = tf.keras.models.load_model(model_path, compile=False)
        with open(labels_path, encoding="utf-8") as f:
            self.classes = sorted(json.load(f)["classes"], key=lambda c: c["index"])
        n_out = self.model.output_shape[-1]
        if n_out != len(self.classes):
            raise ModelNotAvailableError(
                f"Model has {n_out} outputs but class_labels.json lists {len(self.classes)} classes. "
                "Re-run preprocessing and training so they match.")

    def preprocess(self, img):
        """Same steps as training: RGB uint8 -> bilinear resize to 224x224. The model's first layer
        performs the normalisation, so no separate scaling is needed here."""
        arr = np.asarray(img, dtype=np.uint8)
        x = self._tf.image.resize(arr, (IMG_SIZE, IMG_SIZE))
        return self._tf.expand_dims(x, 0)

    def predict(self, src, top_k=3):
        img = validate_image(src)
        probs = self.model(self.preprocess(img), training=False).numpy()[0]
        order = np.argsort(probs)[::-1]
        top = [self._describe(int(i), float(probs[i])) for i in order[:top_k]]
        best = dict(top[0])
        best["top_predictions"] = top
        best["reliable"] = best["confidence"] >= CONFIDENCE_WARNING
        best["info"] = get_disease_info(best["plant_key"], best["disease_key"])
        return best

    def _describe(self, idx, prob):
        c = self.classes[idx]
        return {"class_index": idx, "class_name": c["folder"], "plant": c["plant"],
                "plant_key": c["plant_key"], "disease": c["disease_name"],
                "disease_key": c["disease_key"], "healthy": c["healthy"],
                "confidence": round(prob * 100, 2)}


@functools.lru_cache(maxsize=1)
def get_predictor():
    return PlantDiseasePredictor()


def predict_image(src, top_k=3):
    return get_predictor().predict(src, top_k=top_k)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python -m src.predict path/to/leaf.jpg")
    r = predict_image(sys.argv[1])
    print(f"Plant: {r['plant']} | Disease: {r['disease']} | Confidence: {r['confidence']:.2f}%"
          + ("" if r["reliable"] else "  (LOW CONFIDENCE)"))
    for t in r["top_predictions"]:
        print(f"   {t['confidence']:6.2f}%  {t['plant']} - {t['disease']}")
