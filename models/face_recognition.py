"""OpenCV SFace embedding extraction and cosine identity matching."""

import cv2
import numpy as np


class FaceRecognitionModel:
    def __init__(self, model_path):
        if not model_path.is_file():
            raise FileNotFoundError(
                f"SFace weights are missing: {model_path}. Run `python scripts/download_models.py`."
            )
        self.recognizer = cv2.FaceRecognizerSF.create(str(model_path), "")

    def embedding(self, image_bgr, face_row):
        aligned = self.recognizer.alignCrop(image_bgr, face_row)
        vector = self.recognizer.feature(aligned).astype(np.float32).reshape(-1)
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm == 0:
            raise ValueError("The face embedding could not be normalized.")
        return vector / norm

    @staticmethod
    def match(query, identities, threshold):
        """Return the closest enrolled identity only when it clears the threshold."""
        best_name, best_similarity = "Unknown", -1.0
        for name, embeddings in identities:
            for candidate in embeddings:
                candidate = np.asarray(candidate, dtype=np.float32).reshape(-1)
                if candidate.shape != query.shape:
                    continue
                score = float(np.dot(query, candidate) / (np.linalg.norm(query) * np.linalg.norm(candidate)))
                if score > best_similarity:
                    best_name, best_similarity = name, score
        if best_similarity < threshold:
            return "Unknown", max(0.0, best_similarity)
        return best_name, best_similarity
