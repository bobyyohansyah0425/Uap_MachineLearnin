
from pathlib import Path
import zipfile
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent

# Lokasi dataset
FOURSQUARE_PATH = BASE_DIR / "data" / "indonesia_tourism_final.csv"

AUDIALA_CSV = BASE_DIR / "data" / "audiala" / "audiala_places.csv"
AUDIALA_ZIP = BASE_DIR / "data" / "audiala" / "audiala_places.zip"

OUTPUT_PATH = BASE_DIR / "data" / "combined_tourism.csv"


def read_audiala():
    if AUDIALA_CSV.exists():
        print("Membaca Audiala CSV...")
        return pd.read_csv(
            AUDIALA_CSV,
            low_memory=False
        )

    if AUDIALA_ZIP.exists():
        print("Membaca Audiala ZIP...")
        with zipfile.ZipFile(AUDIALA_ZIP) as z:
            csv_files = [
                name for name in z.namelist()
                if name.lower().endswith(".csv")
            ]

            if not csv_files:
                raise ValueError("CSV tidak ditemukan di ZIP Audiala.")

            with z.open(csv_files[0]) as f:
                return pd.read_csv(f, low_memory=False)

    raise FileNotFoundError(
        "Dataset Audiala tidak ditemukan. "
        "Letakkan audiala_places.csv atau audiala_places.zip "
        "di folder data/audiala/"
    )


def clean_value(value):
    if pd.isna(value):
        return ""
    return str(value).strip()


def make_text(row, columns):
    parts = []

    for col in columns:
        value = clean_value(row.get(col, ""))
        if value:
            parts.append(value)

    return " ".join(parts)


def prepare_audiala(df):
    result = pd.DataFrame()

    result["source_id"] = df["wikidata_id"].fillna("").astype(str)
    result["data_source"] = "Audiala"

    result["name"] = df["name_en"].map(clean_value)
    result["primary_category"] = df["category"].map(clean_value)
    result["categories"] = result["primary_category"]
    result["country"] = df["country_en"].map(clean_value)

    result["locality"] = (
        df["city_en"].map(clean_value)
        if "city_en" in df.columns else ""
    )

    result["region"] = ""
    result["province"] = ""
    result["address"] = ""

    result["latitude"] = pd.to_numeric(
        df["latitude"], errors="coerce"
    )
    result["longitude"] = pd.to_numeric(
        df["longitude"], errors="coerce"
    )

    result["url"] = (
        df["url_en"].map(clean_value)
        if "url_en" in df.columns else ""
    )

    result["description"] = ""

    result["text_features"] = result.apply(
        lambda row: make_text(
            row,
            ["name", "primary_category", "locality", "country"]
        ),
        axis=1
    )

    result["fsq_place_id"] = (
        "audiala:" + result["source_id"]
    )

    return result


def prepare_foursquare(df):
    result = pd.DataFrame()

    result["source_id"] = df["fsq_place_id"].fillna("").astype(str)
    result["data_source"] = "Foursquare"

    result["name"] = df["name"].map(clean_value)
    result["primary_category"] = (
        df["primary_category"].map(clean_value)
    )

    result["categories"] = (
        df["categories"].map(clean_value)
        if "categories" in df.columns
        else result["primary_category"]
    )

    result["country"] = df["country"].map(clean_value)

    # Dataset ini sudah difilter untuk Indonesia.
    result["country"] = result["country"].replace(
        {"ID": "Indonesia"}
    )

    for col in ["address", "locality", "region", "province"]:
        result[col] = (
            df[col].map(clean_value)
            if col in df.columns else ""
        )

    result["latitude"] = pd.to_numeric(
        df["latitude"], errors="coerce"
    )
    result["longitude"] = pd.to_numeric(
        df["longitude"], errors="coerce"
    )

    result["url"] = ""
    result["description"] = ""

    result["text_features"] = (
        df["text_features"].map(clean_value)
        if "text_features" in df.columns
        else ""
    )

    # Tambahkan informasi lokasi dan kategori.
    extra_text = result.apply(
        lambda row: make_text(
            row,
            [
                "name",
                "primary_category",
                "categories",
                "locality",
                "region",
                "province",
                "country",
            ]
        ),
        axis=1
    )

    result["text_features"] = (
        result["text_features"] + " " + extra_text
    ).str.strip()

    result["fsq_place_id"] = (
        "foursquare:" + result["source_id"]
    )

    return result


def main():
    print("\n=== PENGGABUNGAN DATASET ===")

    if not FOURSQUARE_PATH.exists():
        raise FileNotFoundError(
            f"Dataset Foursquare tidak ditemukan: {FOURSQUARE_PATH}"
        )

    audiala = read_audiala()

    print("Membaca Foursquare...")
    foursquare = pd.read_csv(
        FOURSQUARE_PATH,
        low_memory=False,
        encoding="utf-8-sig"
    )

    print(f"Audiala awal    : {len(audiala):,}")
    print(f"Foursquare awal : {len(foursquare):,}")

    audiala_clean = prepare_audiala(audiala)
    foursquare_clean = prepare_foursquare(foursquare)

    combined = pd.concat(
        [audiala_clean, foursquare_clean],
        ignore_index=True
    )

    # Hapus baris tanpa nama atau teks pencarian.
    combined["name"] = combined["name"].fillna("").str.strip()
    combined["text_features"] = (
        combined["text_features"].fillna("").str.strip()
    )

    combined = combined[
        (combined["name"] != "") &
        (combined["text_features"] != "")
    ].copy()

    # Tidak menghapus destinasi berdasarkan nama atau koordinat
    # karena dua sumber bisa memiliki tempat yang berbeda.
    combined.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig"
    )

    print("\n=== HASIL PENGGABUNGAN ===")
    print(f"Audiala diproses    : {len(audiala_clean):,}")
    print(f"Foursquare diproses : {len(foursquare_clean):,}")
    print(f"Total dataset final : {len(combined):,}")
    print(f"File tersimpan      : {OUTPUT_PATH}")

    print("\nJumlah berdasarkan sumber:")
    print(combined["data_source"].value_counts())

    print("\nPenggabungan selesai.")


if __name__ == "__main__":
    main()
