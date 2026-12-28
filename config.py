
"""
config.py
=========
Konfigurasi Tourism Recommender.

Dataset destinasi:
    Audiala + Kaggle Indonesia Tourism

Model klasifikasi:
    MobileNetV2 dan ResNet50 - Intel Image Classification

Metode rekomendasi:
    TF-IDF + Cosine Similarity
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# ROOT PROJECT
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# DATASET INTEL IMAGE CLASSIFICATION
# ---------------------------------------------------------------------------
INTEL_TRAIN_DIR = (
    BASE_DIR / "data" / "intel" / "train" / "seg_train"
)

INTEL_TEST_DIR = (
    BASE_DIR / "data" / "intel" / "test" / "seg_test" / "seg_test"
)


# ---------------------------------------------------------------------------
# DATASET AUDIALA + KAGGLE
# ---------------------------------------------------------------------------
TOURISM_CSV_PATH = (
    BASE_DIR / "data" / "combined_tourism.csv"
)

CSV_SEPARATOR = ","
CSV_ENCODING = "utf-8-sig"


# ---------------------------------------------------------------------------
# PEMETAAN KOLOM DATASET
# ---------------------------------------------------------------------------
COL_ID = "place_id"
COL_NAME = "name"
COL_COUNTRY = "country"
COL_CATEGORY = "category"
COL_CATEGORY_GROUP = "category_group"
COL_DESCRIPTION = "description"

COL_LATITUDE = "latitude"
COL_LONGITUDE = "longitude"

TEXT_COLUMNS_FOR_TFIDF = [
    "text"
]

# Tidak membatasi negara secara default.
DEFAULT_COUNTRY_FILTER = None


# ---------------------------------------------------------------------------
# PATH MODEL MOBILENETV2
# ---------------------------------------------------------------------------
MODEL_DIR = BASE_DIR / "models"

MODEL_PATH = (
    MODEL_DIR / "mobilenetv2_intel.keras"
)

CLASS_NAMES_PATH = (
    MODEL_DIR / "class_names.json"
)


# ---------------------------------------------------------------------------
# MODEL PEMBANDING (RESNET50) DAN DAFTAR MODEL
# ---------------------------------------------------------------------------
RESNET50_MODEL_PATH = (
    MODEL_DIR / "resnet50_intel.keras"
)

# Kedua model memakai urutan kelas yang sama (class_names.json).
# Urutan di bawah ini = urutan pilihan di aplikasi; yang pertama jadi default.
MODELS = {
    "MobileNetV2": MODEL_PATH,
    "ResNet50": RESNET50_MODEL_PATH,
}

TRAINING_NOTEBOOKS = {
    "MobileNetV2": "notebooks/training_mobilenetv2.ipynb",
    "ResNet50": "notebooks/training_resnet50.ipynb",
}

# Hasil evaluasi dan catatan waktu training
REPORTS_DIR = BASE_DIR / "reports"


# ---------------------------------------------------------------------------
# PEMETAAN KELAS GAMBAR KE QUERY REKOMENDASI
# ---------------------------------------------------------------------------
CLASS_QUERIES = {
    "buildings": (
        "building architecture museum monument statue "
        "palace castle bridge tower church temple mosque "
        "cathedral historical cultural landmark"
    ),

    "forest": (
        "forest jungle rainforest park garden "
        "botanical garden nature reserve waterfall "
        "zoo natural landscape"
    ),

    "glacier": (
        "glacier icefield ice cap frozen landscape "
        "snowfield polar glacier"
    ),

    "mountain": (
        "mountain volcano peak highland summit "
        "crater mountain landscape waterfall lake "
        "nature park"
    ),

    "sea": (
        "sea beach coast island ocean bay "
        "coastal landscape lighthouse seaside "
        "marine tourism"
    ),

    "street": (
        "street city urban locality neighbourhood "
        "town village square market shopping district "
        "city centre"
    ),
}


# ---------------------------------------------------------------------------
# PARAMETER MODEL MOBILENETV2
# ---------------------------------------------------------------------------
IMG_SIZE = (224, 224)

BATCH_SIZE = 32

EPOCHS_HEAD = 8

EPOCHS_FINE_TUNE = 8

FINE_TUNE_AT = 100

# ResNet50: layer sebelum indeks ini dibekukan saat fine-tuning.
# 143 = awal blok conv5 (hanya blok terakhir yang dilatih ulang).
RESNET50_FINE_TUNE_AT = 143

SEED = 42


# ---------------------------------------------------------------------------
# NAMA KELAS GAMBAR
# ---------------------------------------------------------------------------
DEFAULT_CLASS_NAMES = [
    "buildings",
    "forest",
    "glacier",
    "mountain",
    "sea",
    "street",
]
