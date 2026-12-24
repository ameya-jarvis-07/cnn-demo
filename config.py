"""Project paths and runtime settings."""

from pathlib import Path
import os

ROOT_DIR = Path(__file__).resolve().parent
DATA_DIR = ROOT_DIR / "datasets"
MODEL_DIR = ROOT_DIR / "trained_models"
ASSET_DIR = ROOT_DIR / "assets"
DATABASE_PATH = Path(os.getenv("FACE_ANALYSIS_DB", str(ROOT_DIR / "face_analysis.sqlite3")))

AGE_MODEL_PATH = Path(os.getenv("AGE_MODEL_PATH", str(MODEL_DIR / "age_model.keras")))
EMOTION_MODEL_PATH = Path(os.getenv("EMOTION_MODEL_PATH", str(MODEL_DIR / "emotion_model.keras")))
YUNET_MODEL_PATH = Path(os.getenv("YUNET_MODEL_PATH", str(MODEL_DIR / "face_detection_yunet_2023mar.onnx")))
SFACE_MODEL_PATH = Path(os.getenv("SFACE_MODEL_PATH", str(MODEL_DIR / "face_recognition_sface_2021dec.onnx")))

FACE_MATCH_THRESHOLD = float(os.getenv("FACE_MATCH_THRESHOLD", "0.363"))
if not 0.0 <= FACE_MATCH_THRESHOLD <= 1.0:
    raise ValueError("FACE_MATCH_THRESHOLD must be between 0 and 1.")
EMOTION_LABELS = ("Angry", "Disgust", "Fear", "Happy", "Sad", "Surprise", "Neutral")
AGE_MIN, AGE_MAX = 0.0, 116.0
