"""
classifier.py
=============
Pembungkus model klasifikasi (MobileNetV2 / ResNet50) untuk inferensi.

Penting: kedua model menyimpan preprocess_input masing-masing DI DALAM model
(lihat notebook training):
    MobileNetV2 -> skala ke [-1, 1]
    ResNet50    -> RGB ke BGR, lalu dikurangi rata-rata ImageNet
Karena itu saat inferensi gambar cukup di-resize ke 224x224 dengan nilai
piksel mentah 0-255. Jangan menormalisasi ulang.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

import config


def load_class_names() -> list[str]:
    path = Path(config.CLASS_NAMES_PATH)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return list(config.DEFAULT_CLASS_NAMES)


class SceneClassifier:
    def __init__(
        self,
        model_path: str | Path | None = None,
        model_name: str = "MobileNetV2",
    ):
        import tensorflow as tf  # impor lambat; ditunda sampai dibutuhkan

        model_path = (
            Path(model_path) if model_path else Path(config.MODELS[model_name])
        )
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model belum ditemukan: {model_path}\n"
                f"Jalankan notebook {config.TRAINING_NOTEBOOKS[model_name]} "
                "terlebih dahulu."
            )
        self.model_name = model_name
        self.model = tf.keras.models.load_model(model_path)
        self.class_names = load_class_names()

    def preprocess(self, image: Image.Image) -> np.ndarray:
        image = image.convert("RGB").resize(config.IMG_SIZE)
        arr = np.asarray(image, dtype="float32")  # 0-255, tanpa normalisasi
        return np.expand_dims(arr, axis=0)

    def predict(self, image: Image.Image) -> dict:
        probs = self.model.predict(self.preprocess(image), verbose=0)[0]
        order = np.argsort(probs)[::-1]
        return {
            "label": self.class_names[int(order[0])],
            "confidence": float(probs[order[0]]),
            "probabilities": {self.class_names[i]: float(probs[i]) for i in order},
        }
