"""Download the OpenCV Zoo YuNet and SFace ONNX model files."""

from pathlib import Path
from urllib.request import urlopen

from config import MODEL_DIR


MODELS = {
    "face_detection_yunet_2023mar.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/refs/heads/main/models/"
        "face_detection_yunet/face_detection_yunet_2023mar.onnx"
    ),
    "face_recognition_sface_2021dec.onnx": (
        "https://github.com/opencv/opencv_zoo/raw/refs/heads/main/models/"
        "face_recognition_sface/face_recognition_sface_2021dec.onnx"
    ),
}


def main():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    for filename, url in MODELS.items():
        destination = MODEL_DIR / filename
        if destination.exists() and destination.stat().st_size:
            print(f"Already present: {destination}")
            continue
        print(f"Downloading {filename}")
        with urlopen(url, timeout=60) as response, destination.open("wb") as target:
            target.write(response.read())
        if destination.stat().st_size < 100_000:
            destination.unlink()
            raise RuntimeError(f"Downloaded model file is unexpectedly small: {filename}")
        print(f"Saved {destination}")


if __name__ == "__main__":
    main()
