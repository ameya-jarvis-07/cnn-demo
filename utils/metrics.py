"""Small helpers for reporting measured model metrics."""

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, mean_absolute_error


def emotion_metrics(y_true, probabilities, labels):
    predicted = np.asarray(probabilities).argmax(axis=1)
    return {
        "accuracy": float(accuracy_score(y_true, predicted)),
        "mae": None,
        "confusion_matrix": confusion_matrix(y_true, predicted, labels=range(len(labels))).tolist(),
        "classification_report": classification_report(
            y_true, predicted, labels=range(len(labels)), target_names=labels,
            output_dict=True, zero_division=0,
        ),
    }


def age_metrics(y_true, predicted):
    return {"mae_years": float(mean_absolute_error(y_true, predicted))}


def face_verification_metrics(labels, similarities, threshold):
    labels = np.asarray(labels, dtype=bool)
    accepted = np.asarray(similarities) >= threshold
    negatives = ~labels
    positives = labels
    false_accepts = int(np.sum(accepted & negatives))
    false_rejects = int(np.sum(~accepted & positives))
    false_accept_rate = false_accepts / int(negatives.sum()) if negatives.any() else None
    false_reject_rate = false_rejects / int(positives.sum()) if positives.any() else None
    precision = float(np.sum(accepted & positives) / max(1, int(accepted.sum())))
    return {
        "precision": precision,
        "false_accept_rate": float(false_accept_rate) if false_accept_rate is not None else None,
        "false_reject_rate": float(false_reject_rate) if false_reject_rate is not None else None,
    }
