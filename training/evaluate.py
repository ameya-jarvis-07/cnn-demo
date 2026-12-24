"""Evaluate trained models on held-out FER-2013 and UTKFace test partitions."""

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import ConfusionMatrixDisplay, classification_report, confusion_matrix, mean_absolute_error

from config import AGE_MAX, AGE_MODEL_PATH, EMOTION_LABELS, EMOTION_MODEL_PATH, MODEL_DIR, ROOT_DIR
from training.datasets import AgeSequence, load_fer2013, split_paths, utkface_manifest
from utils.visualization import save_training_curves


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fer-csv", default=str(ROOT_DIR / "datasets" / "fer2013.csv"))
    parser.add_argument("--utkface", default=str(ROOT_DIR / "datasets" / "UTKFace"))
    args = parser.parse_args()
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    emotion_path = Path(EMOTION_MODEL_PATH)
    if emotion_path.is_file():
        _, _, (x_test, y_test) = load_fer2013(args.fer_csv)
        model = tf.keras.models.load_model(emotion_path)
        probabilities = model.predict(x_test, verbose=0)
        predicted = probabilities.argmax(axis=1)
        matrix = confusion_matrix(y_test, predicted, labels=range(len(EMOTION_LABELS)))
        report = classification_report(
            y_test, predicted, labels=range(len(EMOTION_LABELS)),
            target_names=EMOTION_LABELS, output_dict=True, zero_division=0,
        )
        ConfusionMatrixDisplay(matrix, display_labels=EMOTION_LABELS).plot(
            xticks_rotation=45, cmap="Blues", colorbar=False
        )
        plt.tight_layout()
        plt.savefig(MODEL_DIR / "emotion_confusion_matrix.png", dpi=150)
        plt.close()
        history_file = MODEL_DIR / "emotion_evaluation.json"
        training_history = json.loads(history_file.read_text(encoding="utf-8")).get("history", {})
        save_training_curves(training_history, MODEL_DIR / "emotion_training_curves.png")
        emotion_result = {
            "status": "measured",
            "dataset": str(Path(args.fer_csv).resolve()),
            "test_samples": int(len(y_test)),
            "accuracy": float(np.mean(y_test == predicted)),
            "classification_report": report,
            "confusion_matrix": matrix.tolist(),
            "history": training_history,
        }
        inference_batch = x_test[:min(256, len(x_test))]
        started = time.perf_counter()
        model.predict(inference_batch, verbose=0)
        measured_ms = (time.perf_counter() - started) * 1000 / len(inference_batch)
        emotion_result["inference_ms_per_image"] = measured_ms
        emotion_result["inference_fps"] = 1000.0 / measured_ms if measured_ms else 0.0
        (MODEL_DIR / "emotion_evaluation.json").write_text(json.dumps(emotion_result, indent=2), encoding="utf-8")
        print(json.dumps(emotion_result, indent=2))
    else:
        print(f"Skipped expression evaluation: model not found at {emotion_path}")
    age_path = Path(AGE_MODEL_PATH)
    if age_path.is_file():
        paths, ages = utkface_manifest(args.utkface)
        _, _, test = split_paths(paths, ages)
        model = tf.keras.models.load_model(age_path)
        test_data = AgeSequence(*test)
        predictions = model.predict(test_data, verbose=0).reshape(-1) * AGE_MAX
        training_report_path = MODEL_DIR / "age_evaluation.json"
        training_history = (
            json.loads(training_report_path.read_text(encoding="utf-8")).get("history", {})
            if training_report_path.is_file() else {}
        )
        save_training_curves(training_history, MODEL_DIR / "age_training_curves.png")
        result = {
            "status": "measured",
            "dataset": str(Path(args.utkface).resolve()),
            "age_test_samples": len(test[1]),
            "age_test_mae_years": float(mean_absolute_error(test[1], predictions)),
            "history": training_history,
        }
        first_images, _ = test_data[0]
        started = time.perf_counter()
        model.predict(first_images, verbose=0)
        measured_ms = (time.perf_counter() - started) * 1000 / len(first_images)
        result["inference_ms_per_image"] = measured_ms
        result["inference_fps"] = 1000.0 / measured_ms if measured_ms else 0.0
        (MODEL_DIR / "age_evaluation.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(json.dumps(result, indent=2))
    else:
        print(f"Skipped age evaluation: model not found at {age_path}")


if __name__ == "__main__":
    main()
