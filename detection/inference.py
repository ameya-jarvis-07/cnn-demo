"""End-to-end face analysis with optional trained age and expression models."""

import time

import cv2
import numpy as np

from config import AGE_MAX, AGE_MODEL_PATH, EMOTION_LABELS, EMOTION_MODEL_PATH, FACE_MATCH_THRESHOLD
from config import SFACE_MODEL_PATH, YUNET_MODEL_PATH
from detection.face_detector import FaceDetector
from detection.preprocessing import age_input, crop_face, emotion_input
from models.face_recognition import FaceRecognitionModel


class FacePipeline:
    def __init__(self, database, threshold=FACE_MATCH_THRESHOLD):
        self.database = database
        self.threshold = threshold
        self.detector = FaceDetector(YUNET_MODEL_PATH)
        self.recognizer = FaceRecognitionModel(SFACE_MODEL_PATH)
        from tensorflow.keras.models import load_model

        self.age_model = load_model(AGE_MODEL_PATH) if AGE_MODEL_PATH.is_file() else None
        self.emotion_model = load_model(EMOTION_MODEL_PATH) if EMOTION_MODEL_PATH.is_file() else None

    @property
    def model_status(self):
        return {
            "Face detection": "Ready",
            "Face recognition": "Ready",
            "Age estimation": "Ready" if self.age_model else "Not trained",
            "Expression recognition": "Ready" if self.emotion_model else "Not trained",
        }

    def analyze(self, image_bgr):
        started = time.perf_counter()
        results = []
        identities = self.database.list_embeddings()
        for face_row in self.detector.detect(image_bgr):
            face = crop_face(image_bgr, face_row)
            identity_embedding = self.recognizer.embedding(image_bgr, face_row)
            name, similarity = self.recognizer.match(identity_embedding, identities, self.threshold)
            age = None
            if self.age_model is not None:
                age = float(self.age_model.predict(age_input(face), verbose=0)[0][0]) * AGE_MAX
            expression, expression_confidence = None, None
            if self.emotion_model is not None:
                probabilities = self.emotion_model.predict(emotion_input(face), verbose=0)[0]
                index = int(np.argmax(probabilities))
                expression, expression_confidence = EMOTION_LABELS[index], float(probabilities[index])
            results.append({
                "face": face_row,
                "identity": name,
                "similarity": similarity,
                "age": age,
                "expression": expression,
                "expression_confidence": expression_confidence,
            })
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return results, elapsed_ms


def annotate_frame(image_bgr, results):
    output = image_bgr.copy()
    for result in results:
        x, y, width, height = (int(round(value)) for value in result["face"][:4])
        labels = [f'{result["identity"]} ({result["similarity"]:.0%})']
        labels.append(f"Age ~{result['age']:.0f}" if result["age"] is not None else "Age unavailable")
        if result["expression"] is not None:
            labels.append(f'{result["expression"]} {result["expression_confidence"]:.0%}')
        else:
            labels.append("Expression unavailable")
        text = " | ".join(labels)
        cv2.rectangle(output, (x, y), (x + width, y + height), (0, 210, 150), 2)
        cv2.putText(output, text, (x, max(22, y - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.48,
                    (0, 210, 150), 2, cv2.LINE_AA)
    return output
