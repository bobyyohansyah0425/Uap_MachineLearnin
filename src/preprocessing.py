"""
preprocessing.py
================
Pemuatan, inspeksi, dan pembersihan data tabular Audiala Places.

Jalankan sebagai skrip untuk MEMERIKSA struktur CSV sebelum diolah:

    python -m src.preprocessing
    python -m src.preprocessing path/ke/file.csv
"""

from __future__ import annotations

import re
import sys
import warnings
from pathlib import Path

import pandas as pd

import config


def load_places(csv_path: str | Path | None = None) -> pd.DataFrame:
    """Baca CSV Audiala dengan pemisah dan encoding dari config."""
    csv_path = Path(csv_path) if csv_path else Path(config.AUDIALA_CSV_PATH)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"File CSV tidak ditemukan: {csv_path}\n"
            "Letakkan CSV Audiala di path tersebut atau ubah AUDIALA_CSV_PATH "
            "di config.py."
        )
    return pd.read_csv(
        csv_path,
        sep=config.CSV_SEPARATOR,
        encoding=config.CSV_ENCODING,
        low_memory=False,
        on_bad_lines="warn",
    )


def inspect_dataframe(df: pd.DataFrame, n_samples: int = 3) -> str:
    """Ringkasan struktur dataset sebagai teks: ukuran, kolom, tipe, null, contoh."""
    lines = [f"Jumlah baris : {len(df):,}", f"Jumlah kolom : {df.shape[1]}", ""]
    lines.append(f"{'No':<4}{'Kolom':<32}{'Tipe':<12}{'Kosong':>10}{'Unik':>10}  Contoh")
    lines.append("-" * 100)
    for i, col in enumerate(df.columns):
        series = df[col]
        sample = series.dropna().astype(str).head(1)
        sample_txt = (sample.iloc[0][:40] if len(sample) else "-").replace("\n", " ")
        lines.append(
            f"{i:<4}{str(col)[:30]:<32}{str(series.dtype):<12}"
            f"{series.isna().sum():>10,}{series.nunique(dropna=True):>10,}  {sample_txt}"
        )
    lines.append("")
    lines.append(f"{n_samples} baris pertama:")
    lines.append(df.head(n_samples).to_string(max_colwidth=50))
    return "\n".join(lines)


def check_configured_columns(df: pd.DataFrame) -> dict[str, bool]:
    """Periksa apakah kolom di config.py benar-benar ada di DataFrame."""
    wanted = {
        "COL_NAME": config.COL_NAME,
        "COL_COUNTRY": config.COL_COUNTRY,
        "COL_CATEGORY": config.COL_CATEGORY,
        "COL_DESCRIPTION": config.COL_DESCRIPTION,
    }
    return {k: (v is not None and v in df.columns) for k, v in wanted.items()}


_WS = re.compile(r"\s+")
_HTML = re.compile(r"<[^>]+>")


def clean_text(value) -> str:
    """Bersihkan satu nilai teks: HTML tag, spasi berlebih, NaN -> ''."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    text = _HTML.sub(" ", str(value))
    return _WS.sub(" ", text).strip()



def prepare_places(df: pd.DataFrame, country_filter: str | None = None) -> pd.DataFrame:
    """
    Siapkan DataFrame untuk rekomendasi.

    Hasil memiliki kolom standar:
    name, country, category, description, text.
    """

    # Nama tempat wajib tersedia
    if config.COL_NAME is None or config.COL_NAME not in df.columns:
        raise KeyError(
            f"Kolom nama '{config.COL_NAME}' tidak ditemukan di CSV."
        )

    out = pd.DataFrame()

    # Nama tempat
    out["name"] = df[config.COL_NAME].map(clean_text)

    # Deskripsi opsional karena dataset Audiala tidak menyediakannya
    if (
        config.COL_DESCRIPTION is not None
        and config.COL_DESCRIPTION in df.columns
    ):
        out["description"] = df[config.COL_DESCRIPTION].map(clean_text)
    else:
        out["description"] = ""

    # Negara dan kategori
    for std_name, cfg_col in (
        ("country", config.COL_COUNTRY),
        ("category", config.COL_CATEGORY),
    ):
        if cfg_col is not None and cfg_col in df.columns:
            out[std_name] = df[cfg_col].map(clean_text)
        else:
            out[std_name] = ""

    # Gabungkan kolom teks untuk TF-IDF
    parts = []

    for col in config.TEXT_COLUMNS_FOR_TFIDF:
        if col is not None and col in df.columns:
            parts.append(df[col].map(clean_text))

    if not parts:
        raise KeyError(
            "Tidak ada kolom teks TF-IDF yang valid. Periksa config.py."
        )

    out["text"] = pd.concat(parts, axis=1).apply(
        lambda r: " ".join(x for x in r if x),
        axis=1
    )

    # Buang baris tanpa nama atau teks
    out = out[(out["name"] != "") & (out["text"] != "")]

    # Hapus duplikat
    out = out.drop_duplicates(
        subset=["name", "country"]
    ).reset_index(drop=True)

    # Filter negara jika diaktifkan
    country_filter = country_filter or config.DEFAULT_COUNTRY_FILTER

    if country_filter:
        mask = out["country"].str.casefold() == country_filter.casefold()
        out = out[mask].reset_index(drop=True)

        if out.empty:
            warnings.warn(
                f"Filter negara '{country_filter}' menghasilkan 0 baris."
            )

    return out



if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else None
    data = load_places(path)
    print(inspect_dataframe(data))
    print("\nPemeriksaan kolom di config.py:")
    for key, ok in check_configured_columns(data).items():
        print(f"  {key:<16}: {'OK' if ok else 'TIDAK DITEMUKAN -> ubah di config.py'}")
