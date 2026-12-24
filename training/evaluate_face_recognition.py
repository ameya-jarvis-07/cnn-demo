"""Measure SFace verification precision, FAR, FRR, and throughput on labeled pairs."""

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np

from config import FACE_MATCH_THRESHOLD, MODEL_DIR, SFACE_MODEL_PATH, YUNET_MODEL_PATH
from database.db_manager import Database
from detection.face_detector import FaceDetector
from models.face_recognition import FaceRecognitionModel
from utils.metrics import face_verification_metrics


def extract(image_path, detector, recognizer):
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Cannot read image: {image_path}")
    faces = detector.detect(image)
    if len(faces) != 1:
        raise ValueError(f"Expected exactly one face in {image_path}; detected {len(faces)}.")
    return recognizer.embedding(image, faces[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", required=True, help="CSV columns: image_a,image_b,same (1 or 0)")
    parser.add_argument("--threshold", type=float, default=FACE_MATCH_THRESHOLD)
    args = parser.parse_args()
    pairs_path = Path(args.pairs).resolve()
    detector = FaceDetector(YUNET_MODEL_PATH)
    recognizer = FaceRecognitionModel(SFACE_MODEL_PATH)
    labels, scores, timings = [], [], []
    with pairs_path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows or not {"image_a", "image_b", "same"}.issubset(rows[0]):
        raise ValueError("Pairs CSV must have columns image_a,image_b,same and at least one row.")
    if not 0.0 <= args.threshold <= 1.0:
        raise ValueError("Similarity threshold must be between 0 and 1.")
    for row in rows:
        same = row["same"].strip().lower()
        if same not in {"1", "0", "true", "false", "yes", "no", "same", "different"}:
            raise ValueError(f"Unrecognized same/different label: {row['same']!r}")
        paths = [(pairs_path.parent / row[key]).resolve() for key in ("image_a", "image_b")]
        started = time.perf_counter()
        embedding_a = extract(str(paths[0]), detector, recognizer)
        embedding_b = extract(str(paths[1]), detector, recognizer)
        timings.append(time.perf_counter() - started)
        scores.append(float(np.dot(embedding_a, embedding_b)))
        labels.append(same in {"1", "true", "yes", "same"})
    metrics = face_verification_metrics(labels, scores, args.threshold)
    elapsed = float(sum(timings))
    report = {
        "status": "measured",
        "pairs_csv": str(pairs_path),
        "pairs": len(rows),
        "threshold": args.threshold,
        **metrics,
        "mean_pair_inference_ms": float(np.mean(timings) * 1000),
        "pair_throughput_fps": float(len(timings) / elapsed) if elapsed else 0.0,
        "note": "Metrics apply only to the supplied labeled pairs and do not establish general performance.",
    }
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    destination = MODEL_DIR / "face_recognition_evaluation.json"
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    Database().set_model_metadata("face_recognition", {
        "pairs_csv": str(pairs_path),
        "threshold": args.threshold,
        "pairs": len(rows),
        "precision": metrics["precision"],
        "false_accept_rate": metrics["false_accept_rate"],
        "false_reject_rate": metrics["false_reject_rate"],
    })
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
