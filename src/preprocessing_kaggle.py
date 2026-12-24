
import pandas as pd
from pathlib import Path

# Lokasi project
BASE_DIR = Path(__file__).resolve().parent.parent

# File sumber dan hasil
INPUT_PATH = BASE_DIR / "data" / "kaggle_tourism" / "tourism_with_id.csv"
OUTPUT_PATH = BASE_DIR / "data" / "tourism_kaggle_clean.csv"


def preprocess():
    print("Membaca dataset Kaggle...")
    df = pd.read_csv(INPUT_PATH)

    # Ambil kolom yang diperlukan
    df = df[[
        "Place_Id",
        "Place_Name",
        "Description",
        "Category",
        "City",
        "Price",
        "Rating",
        "Lat",
        "Long"
    ]].copy()

    # Sesuaikan nama kolom dengan recommender
    df = df.rename(columns={
        "Place_Id": "place_id",
        "Place_Name": "name",
        "Description": "description",
        "Category": "category",
        "City": "locality",
        "Price": "price",
        "Rating": "rating",
        "Lat": "latitude",
        "Long": "longitude"
    })

    # Tambahkan informasi lokasi dan sumber data
    df["country"] = "Indonesia"
    df["province"] = df["locality"]
    df["region"] = df["locality"]
    df["address"] = df["name"] + ", " + df["locality"] + ", Indonesia"
    df["data_source"] = "Kaggle Indonesia Tourism"

    # Gabungkan informasi untuk TF-IDF
    df["text"] = (
        df["name"].fillna("") + " " +
        df["description"].fillna("") + " " +
        df["category"].fillna("") + " " +
        df["locality"].fillna("")
    )

    # Hapus data yang tidak memenuhi syarat
    df = df.dropna(subset=[
        "name", "description", "category",
        "latitude", "longitude"
    ])

    # Simpan dataset baru
    df.to_csv(OUTPUT_PATH, index=False, encoding="utf-8-sig")

    print("\n=== PREPROCESSING SELESAI ===")
    print("Jumlah destinasi:", len(df))
    print("Jumlah kolom:", len(df.columns))
    print("Kategori:")
    print(df["category"].value_counts())
    print("\nFile tersimpan:", OUTPUT_PATH)


if __name__ == "__main__":
    preprocess()
