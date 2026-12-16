"""
Aplikasi web Streamlit:
Implementasi MobileNetV2 dan Content-Based Filtering untuk Klasifikasi
Pemandangan dan Rekomendasi Destinasi Wisata.

Jalankan dari folder root proyek:
    streamlit run app/streamlit_app.py
"""

import sys
from pathlib import Path

# Pastikan folder root proyek ada di sys.path agar `import config` dan `src.*` bekerja
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import streamlit as st
from PIL import Image

import config
from src.preprocessing import check_configured_columns, load_places, prepare_places
from src.recommender import PlaceRecommender

st.set_page_config(page_title="Klasifikasi Pemandangan & Rekomendasi Wisata", page_icon="🏞️", layout="wide")


# ----------------------------------------------------------------------
# Loader (di-cache agar tidak dimuat ulang tiap interaksi)
# ----------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model MobileNetV2...")
def get_classifier():
    from src.classifier import SceneClassifier

    return SceneClassifier()


@st.cache_resource(show_spinner="Membangun indeks TF-IDF...")
def get_recommender(csv_path: str, mtime: float):
    # mtime ikut sebagai argumen supaya cache diperbarui saat CSV berubah
    raw = load_places(csv_path)
    problems = [
    k for k, ok in check_configured_columns(raw).items()
    if not ok and k == "COL_NAME"
]
    if problems:
        raise KeyError(
            f"Kolom {problems} di config.py tidak cocok dengan CSV. "
            f"Kolom CSV Anda: {list(raw.columns)}"
        )
    return PlaceRecommender(prepare_places(raw))


# ----------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------
st.title("🏞️ Klasifikasi Pemandangan & Rekomendasi Destinasi Wisata")
st.caption("MobileNetV2 (Transfer Learning) + Content-Based Filtering (TF-IDF & Cosine Similarity)")

# ----------------------------------------------------------------------
# Pemeriksaan prasyarat (pesan jelas jika file belum ada)
# ----------------------------------------------------------------------
model_ok = Path(config.MODEL_PATH).exists()
csv_ok = Path(config.AUDIALA_CSV_PATH).exists()

if not model_ok:
    st.error(
        f"Model belum ditemukan di `{config.MODEL_PATH}`. "
        "Jalankan `notebooks/training_mobilenetv2.ipynb` terlebih dahulu."
    )
if not csv_ok:
    st.error(
        f"CSV Audiala belum ditemukan di `{config.AUDIALA_CSV_PATH}`. "
        "Letakkan file CSV di sana atau ubah `AUDIALA_CSV_PATH` di `config.py`."
    )
if not (model_ok and csv_ok):
    st.stop()

try:
    classifier = get_classifier()
    recommender = get_recommender(str(config.AUDIALA_CSV_PATH), Path(config.AUDIALA_CSV_PATH).stat().st_mtime)
except Exception as exc:  # tampilkan error konfigurasi dengan ramah
    st.error(f"Gagal memuat sumber daya: {exc}")
    st.stop()

# ----------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------
with st.sidebar:
    st.header("Pengaturan")
    top_n = st.slider("Jumlah rekomendasi", 3, 20, 8)
    countries = ["Semua negara"] + recommender.countries()
    default_idx = 0
    if config.DEFAULT_COUNTRY_FILTER and config.DEFAULT_COUNTRY_FILTER in countries:
        default_idx = countries.index(config.DEFAULT_COUNTRY_FILTER)
    country_choice = st.selectbox("Filter negara", countries, index=default_idx)
    extra = st.text_input("Kata kunci tambahan (opsional)", placeholder="mis. beach snorkeling")
    st.divider()
    st.caption(f"Total destinasi terindeks: **{len(recommender.places):,}**")

country_filter = None if country_choice == "Semua negara" else country_choice

# ----------------------------------------------------------------------
# Upload & klasifikasi
# ----------------------------------------------------------------------
uploaded = st.file_uploader("Unggah gambar pemandangan", type=["jpg", "jpeg", "png", "webp"])

if uploaded is None:
    st.info("Unggah gambar (jpg/png) untuk memulai.")
    st.stop()

try:
    image = Image.open(uploaded)
    image.load()
except Exception:
    st.error("File tidak dapat dibaca sebagai gambar. Coba file lain.")
    st.stop()

col_img, col_pred = st.columns([1, 1])

with col_img:
    st.subheader("Gambar")
    st.image(image, use_container_width=True)

with col_pred:
    st.subheader("Hasil Klasifikasi")
    with st.spinner("Memprediksi..."):
        result = classifier.predict(image)
    st.metric("Prediksi", result["label"].capitalize(), f"{result['confidence'] * 100:.2f}% confidence")
    if result["confidence"] < 0.6:
        st.warning("Confidence rendah. Gambar mungkin tidak termasuk 6 kelas yang dikenali model.")

    prob_df = (
        pd.DataFrame({"Kelas": list(result["probabilities"].keys()),
                      "Probabilitas": list(result["probabilities"].values())})
        .set_index("Kelas")
    )
    st.bar_chart(prob_df)

# ----------------------------------------------------------------------
# Rekomendasi
# ----------------------------------------------------------------------
st.divider()
st.subheader(f"Rekomendasi Destinasi untuk kelas “{result['label']}”")
st.caption(f"Query TF-IDF: _{recommender.query_for_class(result['label'])}_")

recs = recommender.recommend_from_class(
    result["label"], top_n=top_n, country=country_filter, extra_keywords=extra
)

if recs.empty:
    st.warning(
        "Tidak ada destinasi yang cocok. Coba pilih 'Semua negara', ubah kata kunci tambahan, "
        "atau sesuaikan `CLASS_QUERIES` di config.py dengan bahasa deskripsi dataset Anda."
    )
else:
    for i, row in recs.iterrows():
        with st.container(border=True):
            c1, c2 = st.columns([4, 1])
            c1.markdown(f"### {i + 1}. {row['name']}")
            c2.metric("Kemiripan", f"{row['similarity']:.3f}")
            meta = [x for x in (row["country"], row["category"]) if x]
            if meta:
                st.markdown("**" + " • ".join(meta) + "**")
            desc = row["description"] or "_(tidak ada deskripsi)_"
            st.write(desc if len(desc) <= 500 else desc[:500].rstrip() + "…")

    with st.expander("Lihat sebagai tabel"):
        table = recs.rename(columns={
            "name": "Nama Wisata", "country": "Negara", "category": "Kategori",
            "description": "Deskripsi", "similarity": "Skor",
        })
        st.dataframe(table, use_container_width=True, hide_index=True)
