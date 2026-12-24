"""Preprocessing shared by training and inference."""

import cv2
import numpy as np


def crop_face(image, face_row):
    x, y, width, height = (int(round(value)) for value in face_row[:4])
    image_height, image_width = image.shape[:2]
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(image_width, x + width), min(image_height, y + height)
    if x2 <= x1 or y2 <= y1:
        raise ValueError("The detected face has an invalid bounding box.")
    return image[y1:y2, x1:x2]


def age_input(face_bgr):
    image = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (128, 128), interpolation=cv2.INTER_AREA)
    return np.expand_dims(image.astype(np.float32) / 255.0, axis=0)


def emotion_input(face_bgr):
    gray = cv2.cvtColor(face_bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (48, 48), interpolation=cv2.INTER_AREA)
    return np.expand_dims(gray.astype(np.float32)[..., np.newaxis] / 255.0, axis=0)
