"""Train an age CNN on locally obtained UTKFace images."""

import argparse
import json

import tensorflow as tf
from sklearn.metrics import mean_absolute_error

from config import AGE_MAX, AGE_MODEL_PATH, DATA_DIR, MODEL_DIR
from database.db_manager import Database
from models.age_model import build_age_model
from training.datasets import AgeSequence, split_paths, utkface_manifest


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(DATA_DIR / "UTKFace"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    paths, ages = utkface_manifest(args.data)
    train, validation, test = split_paths(paths, ages)
    train_data = AgeSequence(*train, batch_size=args.batch_size, shuffle=True)
    val_data = AgeSequence(*validation, batch_size=args.batch_size)
    test_data = AgeSequence(*test, batch_size=args.batch_size)
    model = build_age_model()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=7, restore_best_weights=True),
        tf.keras.callbacks.ModelCheckpoint(AGE_MODEL_PATH, monitor="val_loss", save_best_only=True),
        tf.keras.callbacks.CSVLogger(str(MODEL_DIR / "age_training.csv")),
    ]
    history = model.fit(train_data, validation_data=val_data, epochs=args.epochs, callbacks=callbacks)
    predictions = model.predict(test_data, verbose=0).reshape(-1) * AGE_MAX
    measured_mae = float(mean_absolute_error(test[1], predictions))
    report = {
        "status": "measured",
        "dataset": args.data,
        "test_samples": int(len(test[1])),
        "test_mae_years": measured_mae,
        "history": {key: [float(value) for value in values] for key, values in history.history.items()},
    }
    with open(MODEL_DIR / "age_evaluation.json", "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    Database().set_model_metadata("age", {
        "model_path": str(AGE_MODEL_PATH.resolve()),
        "dataset": args.data,
        "test_samples": int(len(test[1])),
        "test_mae_years": measured_mae,
    })
    print(json.dumps({key: value for key, value in report.items() if key != "history"}, indent=2))


if __name__ == "__main__":
    main()
