"""YuNet face detection using OpenCV's DNN API."""

import cv2


class FaceDetector:
    def __init__(self, model_path, score_threshold=0.8, nms_threshold=0.3, top_k=5000):
        if not model_path.is_file():
            raise FileNotFoundError(
                f"YuNet weights are missing: {model_path}. Run `python scripts/download_models.py`."
            )
        self.detector = cv2.FaceDetectorYN.create(
            str(model_path), "", (320, 320), score_threshold, nms_threshold, top_k
        )

    def detect(self, image_bgr):
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("The input image is empty.")
        height, width = image_bgr.shape[:2]
        self.detector.setInputSize((width, height))
        _, faces = self.detector.detect(image_bgr)
        return [] if faces is None else list(faces)
