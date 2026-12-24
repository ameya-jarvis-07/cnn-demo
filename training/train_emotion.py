"""Train the FER-2013 emotion CNN and save measured reports."""

import argparse
import json
from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.utils import to_categorical

from config import EMOTION_LABELS, MODEL_DIR, ROOT_DIR
from database.db_manager import Database
from models.emotion_model import build_emotion_model
from training.datasets import load_fer2013


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default=str(ROOT_DIR / "datasets" / "fer2013.csv"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    train, validation, test = load_fer2013(args.csv)
    x_train, y_train = train
    x_val, y_val = validation
    x_test, y_test = test
    classes = np.arange(len(EMOTION_LABELS))
    weights = compute_class_weight(class_weight="balanced", classes=classes, y=y_train)
    model = build_emotion_model()
    output = MODEL_DIR / "emotion_model.keras"
    output.parent.mkdir(parents=True, exist_ok=True)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=7, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(output, monitor="val_loss", save_best_only=True),
        tf.keras.callbacks.CSVLogger(str(output.parent / "emotion_training.csv")),
    ]
    history = model.fit(
        x_train, to_categorical(y_train, len(classes)),
        validation_data=(x_val, to_categorical(y_val, len(classes))),
        epochs=args.epochs, batch_size=args.batch_size,
        class_weight=dict(enumerate(weights)), callbacks=callbacks,
    )
    loss, accuracy = model.evaluate(x_test, to_categorical(y_test, len(classes)), verbose=0)
    report = {
        "status": "measured",
        "dataset": str(Path(args.csv).resolve()),
        "test_samples": int(len(y_test)),
        "test_loss": float(loss),
        "test_accuracy": float(accuracy),
        "labels": list(EMOTION_LABELS),
        "history": {key: [float(value) for value in values] for key, values in history.history.items()},
    }
    with open(output.parent / "emotion_evaluation.json", "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    Database().set_model_metadata("emotion", {
        "model_path": str(output.resolve()),
        "dataset": str(Path(args.csv).resolve()),
        "test_samples": int(len(y_test)),
        "test_accuracy": float(accuracy),
        "test_loss": float(loss),
    })
    print(json.dumps({key: value for key, value in report.items() if key != "history"}, indent=2))


if __name__ == "__main__":
    main()
