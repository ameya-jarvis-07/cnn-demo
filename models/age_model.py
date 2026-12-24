"""CNN regressor for approximate age estimation."""

import tensorflow as tf
from tensorflow.keras import layers, models


def build_age_model(input_shape=(128, 128, 3)):
    """Build a CNN that predicts age normalized to [0, 1]."""
    inputs = layers.Input(shape=input_shape)
    x = layers.RandomFlip("horizontal")(inputs)
    x = layers.RandomRotation(0.04)(x)
    for filters in (32, 64, 128, 256):
        x = layers.Conv2D(filters, 3, padding="same", activation="relu")(x)
        x = layers.BatchNormalization()(x)
        x = layers.MaxPooling2D()(x)
        x = layers.Dropout(0.15 if filters < 128 else 0.25)(x)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.4)(x)
    outputs = layers.Dense(1, activation="sigmoid", name="normalized_age")(x)
    model = models.Model(inputs, outputs, name="age_cnn")
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="mae", metrics=["mae"])
    return model
