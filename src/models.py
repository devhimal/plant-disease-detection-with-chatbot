"""Model definitions. Both CNNs take raw 224x224x3 pixels in [0, 255]; normalisation is a layer
INSIDE the model so training, evaluation and the dashboard can never disagree on preprocessing."""
from tensorflow import keras

from src.config import IMG_SIZE

L = keras.layers


def compile_model(model, lr):
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr),
                  loss="categorical_crossentropy", metrics=["accuracy"])
    return model


def build_mobilenetv2(num_classes):
    """Transfer learning. Returns (model, base, pretrained_weights_loaded)."""
    pretrained = True
    try:
        base = keras.applications.MobileNetV2(include_top=False, weights="imagenet",
                                              input_shape=(IMG_SIZE, IMG_SIZE, 3))
    except Exception as exc:  # no internet / weights not cached
        print(f"WARNING: could not load ImageNet weights ({exc}). Training MobileNetV2 from scratch.")
        base = keras.applications.MobileNetV2(include_top=False, weights=None,
                                              input_shape=(IMG_SIZE, IMG_SIZE, 3))
        pretrained = False
    base.trainable = not pretrained
    inputs = keras.Input((IMG_SIZE, IMG_SIZE, 3), name="image")
    x = L.Rescaling(1 / 127.5, offset=-1, name="rescale_minus1_1")(inputs)  # = mobilenet_v2.preprocess_input
    x = base(x, training=False)
    x = L.GlobalAveragePooling2D()(x)
    x = L.Dropout(0.3)(x)
    x = L.Dense(256, activation="relu")(x)
    x = L.Dropout(0.3)(x)
    outputs = L.Dense(num_classes, activation="softmax", name="predictions")(x)
    return keras.Model(inputs, outputs, name="plantcare_mobilenetv2"), base, pretrained


def build_custom_cnn(num_classes):
    inputs = keras.Input((IMG_SIZE, IMG_SIZE, 3), name="image")
    x = L.Rescaling(1 / 255.0, name="rescale_0_1")(inputs)
    for filters in (32, 64, 128, 256):
        x = L.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = L.BatchNormalization()(x); x = L.Activation("relu")(x)
        x = L.Conv2D(filters, 3, padding="same", use_bias=False)(x)
        x = L.BatchNormalization()(x); x = L.Activation("relu")(x)
        x = L.MaxPooling2D()(x)
        x = L.Dropout(0.2)(x)
    x = L.GlobalAveragePooling2D()(x)
    x = L.Dense(256, activation="relu")(x)
    x = L.Dropout(0.4)(x)
    outputs = L.Dense(num_classes, activation="softmax", name="predictions")(x)
    return keras.Model(inputs, outputs, name="plantcare_custom_cnn"), None, False


def unfreeze_top_layers(base, n_layers=40):
    """Fine-tuning: unfreeze the last n layers of the base, keep BatchNorm layers frozen."""
    base.trainable = True
    for layer in base.layers[:-n_layers]:
        layer.trainable = False
    for layer in base.layers:
        if isinstance(layer, L.BatchNormalization):
            layer.trainable = False
