
"""
preprocessing.py
Pemuatan dan persiapan dataset pariwisata Audiala + Kaggle.
"""

from __future__ import annotations

import re
import sys
import warnings
from pathlib import Path

import pandas as pd
import config


# =========================================================
# PEMETAAN KATEGORI
# =========================================================

AUDIALA_GROUPS = {
    "architecture": [
        "building", "bridge", "castle", "cathedral",
        "fortification", "tower", "palace", "lighthouse",
        "city-gate", "fountain"
    ],
    "culture": [
        "museum", "statue", "monument", "memorial",
        "theatre", "opera-house", "archaeological-site",
        "library", "cemetery"
    ],
    "religious": [
        "church", "mosque", "temple", "monastery",
        "religious-site", "shinto-shrine", "synagogue"
    ],
    "nature": [
        "park", "garden", "botanical-garden", "mountain",
        "lake", "cave", "waterfall", "zoo"
    ],
    "coastal": [
        "beach", "island", "canal"
    ],
    "urban": [
        "locality", "neighbourhood", "street", "square",
        "town", "village", "market", "university"
    ],
    "entertainment": [
        "amusement-park", "stadium", "attraction"
    ],
    "culinary": [
        "restaurant"
    ]
}

KAGGLE_GROUPS = {
    "budaya": "culture",
    "tempat ibadah": "religious",
    "cagar alam": "nature",
    "bahari": "coastal",
    "taman hiburan": "entertainment",
    "pusat perbelanjaan": "urban"
}

CATEGORY_TO_GROUP = {
    category: group
    for group, categories in AUDIALA_GROUPS.items()
    for category in categories
}


# =========================================================
# LOAD DATASET
# =========================================================

def load_places(csv_path=None):

    csv_path = (
        Path(csv_path)
        if csv_path
        else Path(config.TOURISM_CSV_PATH)
    )

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan: {csv_path}"
        )

    print(f"Membaca dataset: {csv_path}")

    df = pd.read_csv(
        csv_path,
        sep=config.CSV_SEPARATOR,
        encoding=config.CSV_ENCODING,
        low_memory=False
    )

    print(f"Dataset berhasil dibaca: {len(df):,} baris")

    return df


# =========================================================
# CLEAN TEXT
# =========================================================

_WS = re.compile(r"\s+")
_HTML = re.compile(r"<[^>]+>")


def clean_text(value):

    if value is None or pd.isna(value):
        return ""

    text = _HTML.sub(" ", str(value))

    return _WS.sub(" ", text).strip()


# =========================================================
# PEMBENTUKAN CATEGORY GROUP
# =========================================================

def get_category_group(row):

    # Gunakan category_group asli jika tersedia.
    existing_group = clean_text(
        row.get("category_group", "")
    ).casefold()

    if existing_group and existing_group != "nan":
        return existing_group

    category = clean_text(
        row.get("category", "")
    ).casefold()

    # Kategori Kaggle
    if category in KAGGLE_GROUPS:
        return KAGGLE_GROUPS[category]

    # Kategori Audiala
    if category in CATEGORY_TO_GROUP:
        return CATEGORY_TO_GROUP[category]

    return "other"


# =========================================================
# INSPEKSI DATASET
# =========================================================

def inspect_dataframe(df, n_samples=3):

    lines = [
        f"Jumlah baris: {len(df):,}",
        f"Jumlah kolom: {df.shape[1]}",
        "",
        "Daftar kolom:"
    ]

    for col in df.columns:
        lines.append(
            f"- {col}: {df[col].dtype} "
            f"(kosong: {df[col].isna().sum():,})"
        )

    lines.append("")
    lines.append(f"{n_samples} data pertama:")
    lines.append(df.head(n_samples).to_string())

    return "\n".join(lines)


# =========================================================
# PREPARE DATASET
# =========================================================

def prepare_places(df, country_filter=None):

    name_col = "name"

    category_col = (
        "category"
        if "category" in df.columns
        else "primary_category"
    )

    text_col = (
        "text"
        if "text" in df.columns
        else "text_features"
    )

    required = [name_col, category_col, text_col]

    for col in required:
        if col not in df.columns:
            raise KeyError(
                f"Kolom wajib '{col}' tidak ditemukan!"
            )

    out = pd.DataFrame(index=df.index)

    # -----------------------------------------------------
    # ID DAN SUMBER DATA
    # -----------------------------------------------------

    id_col = (
        "place_id"
        if "place_id" in df.columns
        else "fsq_place_id"
    )

    out["place_id"] = (
        df[id_col]
        if id_col in df.columns
        else pd.NA
    )

    out["data_source"] = (
        df["data_source"].map(clean_text)
        if "data_source" in df.columns
        else ""
    )

    # -----------------------------------------------------
    # INFORMASI DESTINASI
    # -----------------------------------------------------

    out["name"] = df[name_col].map(clean_text)

    out["country"] = (
        df["country"].map(clean_text)
        if "country" in df.columns
        else ""
    )

    out["category"] = df[category_col].map(clean_text)

    out["category_group"] = df.apply(
        get_category_group,
        axis=1
    )

    out["description"] = (
        df["description"].map(clean_text)
        if "description" in df.columns
        else ""
    )

    # -----------------------------------------------------
    # INFORMASI LOKASI
    # -----------------------------------------------------

    for col in [
        "province",
        "locality",
        "region",
        "address"
    ]:
        out[col] = (
            df[col].map(clean_text)
            if col in df.columns
            else ""
        )

    # -----------------------------------------------------
    # KOORDINAT
    # -----------------------------------------------------

    for col in ["latitude", "longitude"]:
        out[col] = (
            pd.to_numeric(df[col], errors="coerce")
            if col in df.columns
            else pd.NA
        )

    # -----------------------------------------------------
    # TEKS UNTUK TF-IDF
    # -----------------------------------------------------

    out["text"] = df[text_col].map(clean_text)

    # Pastikan kategori dan kelompok kategori ikut
    # menjadi bagian teks pencarian.
    out["text"] = (
        out["text"] + " "
        + out["category"] + " "
        + out["category_group"] + " "
        + out["name"] + " "
        + out["country"]
    ).map(clean_text)

    # -----------------------------------------------------
    # HAPUS DATA TANPA NAMA
    # -----------------------------------------------------

    out = out[
        (out["name"] != "") &
        (out["text"] != "")
    ].copy()

    # -----------------------------------------------------
    # HAPUS DUPLIKAT ID
    # -----------------------------------------------------

    if out["place_id"].notna().any():
        duplicate_mask = (
            out["place_id"].notna()
            & out["place_id"].duplicated()
        )

        out = out.loc[~duplicate_mask].copy()

    # -----------------------------------------------------
    # FILTER NEGARA
    # -----------------------------------------------------

    if country_filter:
        mask = (
            out["country"].str.casefold()
            == country_filter.casefold()
        )

        out = out[mask].copy()

        if out.empty:
            warnings.warn(
                f"Filter negara '{country_filter}' menghasilkan 0 data."
            )

    out = out.reset_index(drop=True)

    # -----------------------------------------------------
    # LAPORAN PREPROCESSING
    # -----------------------------------------------------

    print("\n=== HASIL PREPROCESSING ===")
    print(f"Total data awal : {len(df):,}")
    print(f"Total data siap : {len(out):,}")
    print(f"Data terhapus   : {len(df) - len(out):,}")

    print("\nJumlah berdasarkan sumber:")
    print(out["data_source"].value_counts())

    print("\nJumlah berdasarkan kelompok kategori:")
    print(out["category_group"].value_counts())

    print("\nKolom hasil preprocessing:")
    print(out.columns.tolist())

    return out


# =========================================================
# CHECK CONFIGURATION
# =========================================================

def check_configured_columns(df):

    columns = [
        "place_id",
        "name",
        "country",
        "category",
        "category_group",
        "text",
        "latitude",
        "longitude",
        "data_source",
        "description"
    ]

    return {
        col: col in df.columns
        for col in columns
    }


# =========================================================
# RUN DIRECTLY
# =========================================================

if __name__ == "__main__":

    path = sys.argv[1] if len(sys.argv) > 1 else None

    data = load_places(path)

    print("\n=== INSPEKSI DATASET ===")
    print(inspect_dataframe(data))

    print("\n=== PEMERIKSAAN KOLOM ===")

    for col, status in check_configured_columns(data).items():
        print(
            f"{col:<22}: "
            f"{'OK' if status else 'TIDAK DITEMUKAN'}"
        )

    prepared = prepare_places(data)

    print("\n=== DATA SIAP REKOMENDASI ===")
    print(prepared.head())
