"""Dataset readers and deterministic train/validation/test splitting."""

from pathlib import Path
import re

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import AGE_MAX


def load_fer2013(csv_path):
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"FER-2013 CSV not found: {path}")
    frame = pd.read_csv(path)
    required = {"emotion", "pixels"}
    if not required.issubset(frame.columns):
        raise ValueError(f"FER-2013 CSV must include columns: {', '.join(sorted(required))}")
    labels = frame["emotion"].astype(int).to_numpy()
    images = np.stack([
        np.fromstring(value, sep=" ", dtype=np.uint8).reshape(48, 48, 1)
        for value in frame["pixels"].astype(str)
    ]).astype(np.float32) / 255.0
    usage = frame["Usage"].str.lower().to_numpy() if "Usage" in frame else None
    if usage is not None and {"training", "publictest", "privatetest"}.issubset(set(usage)):
        train = usage == "training"
        validation = usage == "publictest"
        test = usage == "privatetest"
        return (images[train], labels[train]), (images[validation], labels[validation]), (images[test], labels[test])
    train_x, test_x, train_y, test_y = train_test_split(
        images, labels, test_size=0.15, random_state=42, stratify=labels
    )
    train_x, val_x, train_y, val_y = train_test_split(
        train_x, train_y, test_size=0.1765, random_state=42, stratify=train_y
    )
    return (train_x, train_y), (val_x, val_y), (test_x, test_y)


def utkface_manifest(dataset_dir):
    """Return image paths and ages parsed from UTKFace-style filenames."""
    root = Path(dataset_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"UTKFace directory not found: {root}")
    paths, ages = [], []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue
        match = re.match(r"^(\d{1,3})_", path.name)
        if match and 0 <= int(match.group(1)) <= 116:
            paths.append(str(path))
            ages.append(int(match.group(1)))
    if not paths:
        raise ValueError(f"No UTKFace filenames in expected age_gender_race_date.jpg format under {root}")
    return np.asarray(paths), np.asarray(ages, dtype=np.float32)


def split_paths(paths, ages):
    train_paths, test_paths, train_ages, test_ages = train_test_split(
        paths, ages, test_size=0.15, random_state=42
    )
    train_paths, val_paths, train_ages, val_ages = train_test_split(
        train_paths, train_ages, test_size=0.1765, random_state=42
    )
    return (train_paths, train_ages), (val_paths, val_ages), (test_paths, test_ages)


class AgeSequence:
    """Lazy image reader so training does not load all UTKFace images into RAM."""

    def __new__(cls, paths, ages, batch_size=32, shuffle=False):
        import tensorflow as tf

        class _Sequence(tf.keras.utils.Sequence):
            def __init__(self):
                super().__init__()
                self.paths = np.asarray(paths)
                self.ages = np.asarray(ages, dtype=np.float32) / AGE_MAX
                self.batch_size = batch_size
                self.shuffle = shuffle
                self.indices = np.arange(len(self.paths))
                self.on_epoch_end()

            def __len__(self):
                return int(np.ceil(len(self.paths) / self.batch_size))

            def __getitem__(self, index):
                indices = self.indices[index * self.batch_size:(index + 1) * self.batch_size]
                images = []
                for item in indices:
                    image = cv2.imread(self.paths[item])
                    if image is None:
                        raise ValueError(f"Cannot read image: {self.paths[item]}")
                    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                    image = cv2.resize(image, (128, 128), interpolation=cv2.INTER_AREA)
                    images.append(image.astype(np.float32) / 255.0)
                return np.stack(images), self.ages[indices]

            def on_epoch_end(self):
                if self.shuffle:
                    np.random.default_rng().shuffle(self.indices)

        return _Sequence()
