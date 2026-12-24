
from pathlib import Path
import pandas as pd
import re

BASE_DIR = Path(__file__).resolve().parents[1]

AUDIALA_PATH = BASE_DIR / "data" / "audiala" / "audiala_places.csv"
KAGGLE_PATH = BASE_DIR / "data" / "tourism_kaggle_clean.csv"
OUTPUT_PATH = BASE_DIR / "data" / "combined_tourism.csv"


# Mengelompokkan kategori Audiala
AUDIALA_GROUPS = {
    "architecture": [
        "building", "bridge", "castle", "cathedral", "fortification",
        "tower", "palace", "lighthouse", "city-gate", "fountain"
    ],
    "culture": [
        "museum", "statue", "monument", "memorial", "theatre",
        "opera-house", "archaeological-site", "library", "cemetery"
    ],
    "religious": [
        "church", "mosque", "temple", "monastery", "religious-site",
        "shinto-shrine", "synagogue"
    ],
    "nature": [
        "park", "garden", "botanical-garden", "mountain", "lake",
        "cave", "waterfall", "zoo"
    ],
    "coastal": ["beach", "island", "canal"],
    "urban": [
        "locality", "neighbourhood", "street", "square",
        "town", "village", "market", "university"
    ],
    "entertainment": ["amusement-park", "stadium", "attraction"],
    "culinary": ["restaurant"],
    "other": ["ship"]
}


def get_audiala_group(category):
    for group, categories in AUDIALA_GROUPS.items():
        if category in categories:
            return group
    return "other"


def normalize_key(value):
    if pd.isna(value):
        return ""
    return re.sub(r"\s+", " ", str(value).strip().casefold())


print("Membaca dataset...")

# =========================
# AUDIALA
# =========================
audiala = pd.read_csv(AUDIALA_PATH, low_memory=False)

a = pd.DataFrame({
    "place_id": "audiala:" + audiala["wikidata_id"].fillna(
    pd.Series(audiala.index.astype(str), index=audiala.index)
).astype(str),
    "name": audiala["name_en"],
    "country": audiala["country_en"],
    "category": audiala["category"],
    "category_group": audiala["category"].apply(get_audiala_group),
    "description": "",
    "province": "",
    "locality": audiala["city_en"],
    "region": "",
    "address": "",
    "latitude": audiala["latitude"],
    "longitude": audiala["longitude"],
    "price": None,
    "rating": None,
    "data_source": "Audiala",
    "url": audiala["url_en"]
})

# =========================
# KAGGLE
# =========================
kaggle = pd.read_csv(KAGGLE_PATH, low_memory=False)

KAGGLE_GROUPS = {
    "Budaya": "culture",
    "Tempat Ibadah": "religious",
    "Cagar Alam": "nature",
    "Bahari": "coastal",
    "Taman Hiburan": "entertainment",
    "Pusat Perbelanjaan": "urban"
}

k = pd.DataFrame({
    "place_id": "kaggle:" + kaggle["place_id"].astype(str),
    "name": kaggle["name"],
    "country": kaggle["country"],
    "category": kaggle["category"],
    "category_group": kaggle["category"].map(KAGGLE_GROUPS).fillna("other"),
    "description": kaggle["description"],
    "province": kaggle["province"],
    "locality": kaggle["locality"],
    "region": kaggle["region"],
    "address": kaggle["address"],
    "latitude": kaggle["latitude"],
    "longitude": kaggle["longitude"],
    "price": kaggle["price"],
    "rating": kaggle["rating"],
    "data_source": "Kaggle Indonesia Tourism",
    "url": ""
})

# =========================
# GABUNGKAN
# =========================
combined = pd.concat([a, k], ignore_index=True)

# Pastikan koordinat valid
combined["latitude"] = pd.to_numeric(
    combined["latitude"], errors="coerce"
)
combined["longitude"] = pd.to_numeric(
    combined["longitude"], errors="coerce"
)

combined = combined.dropna(
    subset=["name", "country", "latitude", "longitude"]
)

combined = combined[
    combined["latitude"].between(-90, 90)
    & combined["longitude"].between(-180, 180)
].copy()

# Hapus duplikat berdasarkan nama, kota, dan negara.
# Jika ada duplikat, data Kaggle diprioritaskan.
combined["_name_key"] = combined["name"].apply(normalize_key)
combined["_city_key"] = combined["locality"].apply(normalize_key)
combined["_country_key"] = combined["country"].apply(normalize_key)

combined["_priority"] = combined["data_source"].map({
    "Audiala": 1,
    "Kaggle Indonesia Tourism": 2
})

combined = combined.sort_values("_priority")

before_dedup = len(combined)

combined = combined.drop_duplicates(
    subset=["_name_key", "_city_key", "_country_key"],
    keep="last"
)

duplicates_removed = before_dedup - len(combined)

# Membuat teks untuk TF-IDF
text_columns = [
    "name", "description", "category",
    "category_group", "locality", "region", "country"
]

combined["text"] = combined[text_columns].fillna("").astype(str).agg(
    " ".join, axis=1
)

combined = combined.drop(
    columns=["_name_key", "_city_key", "_country_key", "_priority"]
)

combined = combined.reset_index(drop=True)

# Simpan sebagai file baru
combined.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

print("\n=== HASIL PENGGABUNGAN ===")
print(f"Audiala awal       : {len(audiala):,}")
print(f"Kaggle awal        : {len(kaggle):,}")
print(f"Total sebelum cek  : {before_dedup:,}")
print(f"Duplikat dihapus   : {duplicates_removed:,}")
print(f"Total dataset akhir: {len(combined):,}")

print("\n=== SUMBER DATA ===")
print(combined["data_source"].value_counts().to_string())

print("\n=== KELOMPOK KATEGORI ===")
print(combined["category_group"].value_counts().to_string())

print(f"\nFile tersimpan: {OUTPUT_PATH}")
