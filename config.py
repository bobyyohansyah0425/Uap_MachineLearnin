"""
config.py
=========
SATU-SATUNYA file yang perlu Anda edit untuk menyesuaikan proyek.

Yang perlu disesuaikan:
  1. Path dataset (bagian PATH).
  2. Nama kolom CSV Audiala Places (bagian KOLOM AUDIALA).
  3. (Opsional) kata kunci pencarian per kelas gambar (CLASS_QUERIES).

Tips: jalankan `python -m src.preprocessing` untuk melihat struktur CSV
Audiala Anda (nama kolom, tipe data, nilai kosong, contoh isi), lalu
isi bagian KOLOM AUDIALA sesuai nama kolom yang tampil.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# PATH
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent

# Dataset Intel Image Classification.
# Struktur yang diharapkan:
#   INTEL_TRAIN_DIR/<kelas>/*.jpg   dan   INTEL_TEST_DIR/<kelas>/*.jpg
# Catatan: versi Kaggle asli bertingkat (seg_train/seg_train/<kelas>).
# Jika begitu, arahkan path langsung ke folder yang berisi subfolder kelas.
INTEL_TRAIN_DIR = BASE_DIR / "data" / "intel" / "train" / "seg_train"

INTEL_TEST_DIR = BASE_DIR / "data" / "intel" / "test" / "seg_test" / "seg_test"
# File CSV Audiala Places
AUDIALA_CSV_PATH = BASE_DIR / "data" / "audiala" / "audiala_places.csv"

# Pengaturan pembacaan CSV (ubah jika CSV Anda memakai pemisah/encoding lain)
CSV_SEPARATOR = ","        # contoh lain: ";" atau "\t"
CSV_ENCODING = "utf-8"     # contoh lain: "latin-1", "utf-8-sig"

# Output model
MODEL_DIR = BASE_DIR / "models"
MODEL_PATH = MODEL_DIR / "mobilenetv2_intel.keras"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"

# ---------------------------------------------------------------------------
# KOLOM AUDIALA  (SESUAIKAN dengan header CSV Anda)
# ---------------------------------------------------------------------------
# Nilai di bawah ini hanyalah PLACEHOLDER, bukan nama kolom asli Audiala.
# Ganti dengan nama kolom yang benar-benar ada di CSV Anda.
COL_NAME = "name_en"
COL_COUNTRY = "country_en"
COL_CATEGORY = "category"
COL_DESCRIPTION = None

# Kolom teks yang digabung untuk membangun representasi TF-IDF.
# Boleh berisi lebih dari satu kolom; kolom yang tidak ada akan diabaikan
# dengan peringatan. Contoh: [COL_NAME, COL_CATEGORY, COL_DESCRIPTION]
TEXT_COLUMNS_FOR_TFIDF = [
    COL_NAME,
    COL_CATEGORY,
    COL_COUNTRY,
    "city_en"
]

# Filter negara opsional (mis. "Indonesia"). None = semua negara.
DEFAULT_COUNTRY_FILTER = None

# ---------------------------------------------------------------------------
# PEMETAAN KELAS GAMBAR -> KATA KUNCI PENCARIAN
# ---------------------------------------------------------------------------
# Hasil klasifikasi gambar diubah menjadi "query" teks, lalu dicocokkan ke
# deskripsi destinasi memakai TF-IDF + cosine similarity.
# Query bawaan memakai bahasa Inggris. Jika deskripsi Audiala berbahasa lain,
# ganti kata kuncinya.
CLASS_QUERIES = {
    "buildings": "historic buildings architecture landmark monument palace temple castle museum old town",
    "forest": "forest jungle rainforest national park nature trail trekking wildlife waterfall",
    "glacier": "glacier ice snow frozen polar arctic icefield mountain lake",
    "mountain": "mountain volcano peak hiking trekking highlands summit scenic view crater",
    "sea": "sea beach coast island ocean bay coral snorkeling diving harbour seaside",
    "street": "street city urban market downtown square district shopping old town walk",
}

# ---------------------------------------------------------------------------
# PARAMETER MODEL
# ---------------------------------------------------------------------------
IMG_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS_HEAD = 8        # fase 1: hanya melatih head
EPOCHS_FINE_TUNE = 8   # fase 2: fine-tuning lapisan atas MobileNetV2
FINE_TUNE_AT = 100     # lapisan ke-N ke atas dibuka saat fine-tuning
SEED = 42

# Urutan kelas default (dipakai jika class_names.json belum ada)
DEFAULT_CLASS_NAMES = ["buildings", "forest", "glacier", "mountain", "sea", "street"]
