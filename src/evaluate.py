"""
evaluate.py
===========
Evaluasi dan perbandingan MobileNetV2 vs ResNet50 pada data test yang sama.

Jalankan dari root proyek:
    python -m src.evaluate

Metrik: accuracy, precision, recall, F1-score, confusion matrix, waktu
inferensi, dan waktu training. Semua angka diukur/dibaca saat skrip berjalan;
model yang belum dilatih tidak diberi angka.

Hasil ditulis ke folder reports/.
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import tensorflow as tf
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

import config
from src.classifier import SceneClassifier, load_class_names

TRAINING_TIMES_PATH = config.REPORTS_DIR / "training_times.json"
MOBILENET_NOTEBOOK = config.BASE_DIR / config.TRAINING_NOTEBOOKS["MobileNetV2"]


def device_name() -> str:
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        details = tf.config.experimental.get_device_details(gpus[0])
        return f"GPU {details.get('device_name', '')}".strip()
    return f"CPU {platform.processor() or platform.machine()}"


def mobilenet_time_from_notebook() -> dict | None:
    """Jumlahkan durasi tiap epoch dari log training MobileNetV2 yang tersimpan."""
    if not MOBILENET_NOTEBOOK.exists():
        return None
    notebook = json.loads(MOBILENET_NOTEBOOK.read_text(encoding="utf-8"))
    log = "".join(
        "".join(out.get("text", []))
        for cell in notebook["cells"]
        for out in cell.get("outputs", [])
    )
    log = re.sub(r"\x1b\[[0-9;]*m", "", log)  # buang kode warna terminal
    seconds = [
        int(s) for s in re.findall(r"(\d+)s \d+m?s/step[^\n]*val_accuracy", log)
    ]
    if not seconds:
        return None
    return {
        "seconds": float(sum(seconds)),
        "epochs": len(seconds),
        "device": "CPU, Windows (perangkat training asli)",
        "source": "log tersimpan di training_mobilenetv2.ipynb",
    }


def training_times() -> dict:
    """Hasil pengukuran (training_times.json) lebih diutamakan daripada log lama."""
    times = {}
    from_log = mobilenet_time_from_notebook()
    if from_log:
        times["MobileNetV2"] = from_log
    if TRAINING_TIMES_PATH.exists():
        times.update(json.loads(TRAINING_TIMES_PATH.read_text(encoding="utf-8")))
    return times


def load_test_set(class_names):
    """Sama persis dengan test_ds di notebook training."""
    return tf.keras.utils.image_dataset_from_directory(
        config.INTEL_TEST_DIR,
        seed=config.SEED,
        shuffle=False,
        image_size=config.IMG_SIZE,
        batch_size=config.BATCH_SIZE,
        label_mode="categorical",
        class_names=class_names,
    )


def measure_inference(classifier: SceneClassifier, paths: list, warmup: int = 5):
    """Waktu satu gambar lewat jalur yang sama dengan aplikasi Streamlit."""
    images = [Image.open(p).convert("RGB") for p in paths]
    for image in images[:warmup]:
        classifier.predict(image)  # pemanasan, tidak dihitung
    durations = []
    for image in images:
        start = time.perf_counter()
        classifier.predict(image)
        durations.append((time.perf_counter() - start) * 1000)
    return float(np.mean(durations)), float(np.median(durations))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--samples",
        type=int,
        default=100,
        help="jumlah gambar untuk mengukur waktu inferensi",
    )
    args = parser.parse_args(argv)

    if not Path(config.INTEL_TEST_DIR).is_dir():
        raise SystemExit(
            f"Folder test tidak ditemukan: {config.INTEL_TEST_DIR}\n"
            "Atur INTEL_TEST_DIR di config.py."
        )

    available = {n: Path(p) for n, p in config.MODELS.items() if Path(p).is_file()}
    for name in config.MODELS:
        if name not in available:
            print(f"[DILEWATI] {name}: model belum ada (belum dilatih).")
    if not available:
        raise SystemExit("Tidak ada model untuk dievaluasi.")

    config.REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    class_names = load_class_names()
    labels = list(range(len(class_names)))

    test_ds = load_test_set(class_names)
    file_paths = list(test_ds.file_paths)
    y_true = np.concatenate([np.argmax(y.numpy(), axis=1) for _, y in test_ds])

    # Sampel merata dari seluruh kelas, urutan sama untuk kedua model.
    step = max(1, len(file_paths) // args.samples)
    sample_paths = file_paths[::step][: args.samples]

    times = training_times()
    rows, details, matrices = [], {}, {}

    for name, path in available.items():
        print(f"\n===== {name} =====")
        classifier = SceneClassifier(model_name=name)
        y_pred = np.argmax(classifier.model.predict(test_ds, verbose=0), axis=1)

        macro = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average="macro", zero_division=0
        )
        weighted = precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average="weighted", zero_division=0
        )
        report_args = dict(
            y_true=y_true,
            y_pred=y_pred,
            labels=labels,
            target_names=class_names,
            zero_division=0,
        )
        print(classification_report(digits=4, **report_args))

        mean_ms, median_ms = measure_inference(classifier, sample_paths)
        training = times.get(name, {})
        matrices[name] = confusion_matrix(y_true, y_pred, labels=labels)

        rows.append(
            {
                "Model": name,
                "Accuracy": accuracy_score(y_true, y_pred),
                "Precision (macro)": macro[0],
                "Recall (macro)": macro[1],
                "F1 (macro)": macro[2],
                "Precision (weighted)": weighted[0],
                "Recall (weighted)": weighted[1],
                "F1 (weighted)": weighted[2],
                "Inferensi rata-rata (ms/gambar)": mean_ms,
                "Inferensi median (ms/gambar)": median_ms,
                "Waktu training (detik)": training.get("seconds"),
                "Perangkat training": training.get("device", "tidak tercatat"),
                "Ukuran file (MB)": path.stat().st_size / 1e6,
                "Jumlah parameter": classifier.model.count_params(),
            }
        )
        details[name] = {
            "per_class": classification_report(output_dict=True, **report_args),
            "confusion_matrix": matrices[name].tolist(),
            "training": training,
        }

    table = pd.DataFrame(rows)
    table.to_csv(config.REPORTS_DIR / "comparison.csv", index=False)
    (config.REPORTS_DIR / "evaluation.json").write_text(
        json.dumps(
            {
                "test_images": len(file_paths),
                "inference_device": device_name(),
                "inference_samples": len(sample_paths),
                "classes": class_names,
                "summary": rows,
                "models": details,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    fig, axes = plt.subplots(
        1, len(matrices), figsize=(6.5 * len(matrices), 5), squeeze=False
    )
    for ax, (name, matrix) in zip(axes[0], matrices.items()):
        sns.heatmap(
            matrix, annot=True, fmt="d", cmap="Blues", ax=ax,
            xticklabels=class_names, yticklabels=class_names,
        )
        ax.set_title(f"Confusion Matrix - {name}")
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")
    fig.tight_layout()
    fig.savefig(config.REPORTS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    print("\n===== PERBANDINGAN =====")
    print(table.set_index("Model").T.to_string())
    print(f"\nPerangkat inferensi: {device_name()}")
    devices = {r["Perangkat training"] for r in rows}
    if len(devices) > 1:
        print(
            "PERHATIAN: waktu training diukur di perangkat berbeda, "
            "jadi tidak bisa dibandingkan langsung."
        )
    print(f"Hasil disimpan di: {config.REPORTS_DIR}")
    return table


if __name__ == "__main__":
    main()
