import sys
import json
import base64
from io import BytesIO
from pathlib import Path
from html import escape
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import zipfile

import pandas as pd
import streamlit as st
from PIL import Image

# Root project
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from src.preprocessing import check_configured_columns, load_places, prepare_places
from src.recommender import PlaceRecommender

# True: jika dataset tidak punya URL foto, ambil foto dari Wikipedia (butuh internet).
USE_WIKIPEDIA_PHOTOS = True
MAX_UPLOAD_MB = 10


st.set_page_config(
    page_title="Tourism Recommender",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ----------------------------------------------------------------------
# Ikon dan helper
# ----------------------------------------------------------------------
ICONS = {
    "home": '<path fill="{c}" d="M12 3 2 12h3v9h5v-6h4v6h5v-9h3z"/>',
    "search": '<g fill="none" stroke="{c}" stroke-width="2"><circle cx="10" cy="10" r="7"/>'
              '<path d="m15 15 6 6"/></g>',
    "info": '<g fill="none" stroke="{c}" stroke-width="1.8"><circle cx="12" cy="12" r="10"/>'
            '<path d="M12 11v6M12 7v2"/></g>',
    "cloud": '<path fill="none" stroke="{c}" stroke-width="2" stroke-linecap="round" '
             'stroke-linejoin="round" d="M7 18H6a4.5 4.5 0 0 1-.6-9 6.5 6.5 0 0 1 12.7-.5'
             'A4.8 4.8 0 0 1 18 18h-1M12 21v-9m-3.5 3.5L12 12l3.5 3.5"/>',
    "chart": '<path fill="{c}" d="M2 9h5v12H2zM9.5 3h5v18h-5zM17 12h5v9h-5z"/>',
    "pin": '<path fill="{c}" d="M12 2a7.5 7.5 0 0 0-7.5 7.5C4.5 15 12 22 12 22s7.5-7 '
           '7.5-12.500A7.500 7.500 0 0 0 12 2zm0 10.5a3 3 0 1 1 0-6 3 3 0 0 1 0 6z"/>',
    "globe": '<g fill="none" stroke="{c}" stroke-width="1.7"><circle cx="12" cy="12" r="10"/>'
             '<path d="M2 12h20M12 2c-6 6-6 14 0 20M12 2c6 6 6 14 0 20"/></g>',
}


def svg_uri(body: str, view_box: str = "0 0 24 24") -> str:
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{view_box}">{body}</svg>'
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def icon(name: str, color: str = "#174B3A", size: int = 18) -> str:
    return (f'<img src="{svg_uri(ICONS[name].format(c=color))}" '
            f'width="{size}" height="{size}" alt="">')


def html(content: str):
    st.markdown(content, unsafe_allow_html=True)
    


def image_data_uri(image: Image.Image) -> str:
    preview = image.copy()
    preview.thumbnail((900, 900))
    buffer = BytesIO()
    preview.save(buffer, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def photo_url(row) -> str:
    """URL foto dari kolom dataset (jika ada)."""
    for column in ("image_url", "photo_url", "image", "photo"):
        value = row.get(column)
        if isinstance(value, str) and value.strip().lower().startswith(("http://", "https://")):
            return value.strip()
    return ""


@st.cache_data(show_spinner=False, ttl=86400)
def fetch_wikipedia_photos(names: tuple) -> dict:
    """Foto utama artikel Wikipedia yang judulnya sama dengan nama destinasi."""
    params = {
        "action": "query",
        "format": "json",
        "prop": "pageimages",
        "piprop": "thumbnail",
        "pithumbsize": 500,
        "redirects": 1,
        "titles": "|".join(names),
    }
    request = Request(
        "https://en.wikipedia.org/w/api.php?" + urlencode(params),
        headers={"User-Agent": "TourismRecommender/1.0 (student project)"},
    )
    # Error jaringan dibiarkan naik agar hasil gagal tidak ikut disimpan di cache.
    with urlopen(request, timeout=6) as response:
        query = json.load(response).get("query", {})

    aliases = {}
    for key in ("normalized", "redirects"):
        for item in query.get(key, []):
            aliases[item["from"]] = item["to"]
    thumbs = {
        page.get("title"): page["thumbnail"]["source"]
        for page in query.get("pages", {}).values()
        if "thumbnail" in page
    }

    result = {}
    for name in names:
        title = name
        for _ in range(3):
            title = aliases.get(title, title)
        if title in thumbs:
            result[name] = thumbs[title]
    return result


def find_photos(recs: pd.DataFrame) -> list:
    urls = [photo_url(row) for _, row in recs.iterrows()]
    if not USE_WIKIPEDIA_PHOTOS:
        return urls
    names = [str(n).strip() for n in recs["name"].fillna("")]
    missing = tuple(n for n, u in zip(names, urls) if n and not u and "|" not in n)
    if not missing:
        return urls
    try:
        found = fetch_wikipedia_photos(missing[:50])
    except Exception:
        found = {}
    return [u or found.get(n, "") for n, u in zip(names, urls)]


# Gambar pengganti (ilustrasi polos, bukan foto) bila foto tidak tersedia.
PLACEHOLDER = svg_uri(
    '<rect width="200" height="120" fill="#E6EBE6"/>'
    '<path fill="#B9C7BC" d="M20 95 75 38l22 24 20-32 63 65z"/>'
    '<text x="100" y="111" font-family="sans-serif" font-size="9" fill="#5D6660" '
    'text-anchor="middle">Foto belum tersedia</text>',
    "0 0 200 120",
)


def destination_card(row, url: str) -> str:
    def text(column, fallback):
        value = row.get(column)
        return fallback if pd.isna(value) else str(value)

    name = text("name", "Nama tidak tersedia")
    country = text("country", "Negara tidak tersedia")
    category = text("category", "Kategori tidak tersedia")

    location = '<div class="card-note">Koordinat belum tersedia</div>'
    lat, lon = row.get("latitude"), row.get("longitude")
    if pd.notna(lat) and pd.notna(lon):
        lat, lon = float(lat), float(lon)
        if -90 <= lat <= 90 and -180 <= lon <= 180 and (lat != 0 or lon != 0):
            maps_url = f"https://www.google.com/maps/search/?api=1&query={lat},{lon}"
            location = (
                f'<a class="maps-link" href="{escape(maps_url)}" target="_blank" '
                f'rel="noopener noreferrer">{icon("pin", "#1565D8", 17)}'
                '<span>Lihat di Google Maps</span></a>'
            )

    # Tanpa baris kosong/indentasi agar tidak dibaca Markdown sebagai kode.
    return (
        f'<div class="card"><img class="card-photo" src="{escape(url or PLACEHOLDER)}" '
        f'alt="{escape(name)}"><div class="card-body">'
        f'<div class="card-name" title="{escape(name)}">{escape(name)}</div>'
        f'<div class="card-country">{icon("globe", "#4A524D", 15)}<span>{escape(country)}</span></div>'
        f'<div><span class="chip">{escape(category.title())}</span></div>'
        f'{location}</div></div>'
    )


# ----------------------------------------------------------------------
# CSS
# ----------------------------------------------------------------------
html(
    """
<style>
:root {
    --green: #17432F; --green-dark: #0F2A1F; --green-soft: #DFF0E0;
    --paper: #FBFAF8; --line: #DCDCD8; --ink: #17201B; --muted: #555D63;
}
.stApp { background: var(--paper); color: var(--ink); }
[data-testid="stHeader"] { background: transparent; height: 2.5rem; min-height: 0; }
[data-testid="stToolbarActions"], [data-testid="stAppDeployButton"],
[data-testid="stMainMenu"], [data-testid="stDecoration"], footer { display: none; }
[data-testid="stMainBlockContainer"] { max-width: 1280px; padding: 30px 27px 40px 44px; }
[data-testid="stMainBlockContainer"] > div > [data-testid="stVerticalBlock"],
[data-testid="stMainBlockContainer"] > [data-testid="stVerticalBlock"] { gap: 0; }
[data-testid="stMarkdownContainer"] { margin-bottom: 0; }
[data-testid="stMarkdownContainer"] p { margin-bottom: 0; }

/* Sidebar */
[data-testid="stSidebar"] { background: #F3F3F1; border-right: 1px solid var(--line); }
section[data-testid="stSidebar"][data-collapsed="false"],
section[data-testid="stSidebar"][aria-expanded="true"] {
    width: 257px !important; min-width: 257px !important; max-width: 257px !important;
}
[data-testid="stSidebarContent"] { padding: 0 !important; }
[data-testid="stSidebarHeader"] { height: 62px; padding: 10px; margin: 0; }

[data-testid="stSidebarContent"] [data-testid="stSidebarUserContent"] { padding: 14px 22px 24px !important; }
.brand {
    display: flex;
    flex-direction: column;
    align-items: flex-start;
    gap: 0;
    border-bottom: 1px solid var(--line);
    padding: 0 0 22px;
    margin: 0 2px;
}.brand > img {
    display: block;
    width: 150px;
    height: auto;
    object-fit: contain;
    margin: 0 0 5px 30px;
}.brand-title { color: var(--green-dark); font-size: 27px; line-height: 33px;
    font-weight: 700; padding-left: 6px; white-space: nowrap; }
.side-nav { margin-top: 3px; }
.side-nav a { display: flex; align-items: center; gap: 19px; height: 49px;
    margin-bottom: 5px; padding: 0 13px; border-radius: 6px; font-size: 17px;
    color: var(--ink) !important; text-decoration: none !important; }
.side-nav a:hover { background: #E6E8E3; }
.side-nav a:hover {
    background: #E6E8E3;
}

.side-nav a.active {
    background: transparent !important;
    color: var(--ink) !important;
    font-weight: 400 !important;
}.brand-foot { position: fixed; bottom: 68px; left: 25px; width: 207px;
    border-top: 1px solid var(--line); padding-top: 20px;
    color: var(--muted); font-size: 15px; line-height: 25px; }

/* Header */
/* Header */
.top-nav {
    display: flex;
    gap: 43px;
    height: 58px;
    border-bottom: 1px solid var(--line);
    position: sticky;
    top: 0;
    z-index: 999;
    background: var(--paper);
}.top-nav a { display: flex; align-items: center; height: 58px; font-size: 20px;
    color: var(--ink) !important; text-decoration: none !important;
    border-bottom: 3px solid transparent; }
.top-nav a.active { color: var(--green) !important; font-weight: 700;
    border-bottom-color: var(--green); }
.page-title { color: var(--green-dark); font-size: 49px; line-height: 58px;
    font-weight: 800; margin-top: 33px; letter-spacing: -0.3px; }
.intro-text { color: var(--muted); font-size: 20px; line-height: 30px; margin-bottom: 30px; }

/* Panel */
.st-key-upload_panel, .st-key-result_panel, .st-key-rec_panel {
    border: 1px solid var(--line) !important; border-radius: 7px; gap: 0;
}
.st-key-upload_panel { height: auto; min-height: 336px; padding: 20px 19px 14px 21px; }
.st-key-result_panel { min-height: 336px; padding: 17px 16px 14px 13px; }
.st-key-rec_panel { padding: 13px 11px 11px; margin-top: 28px; }
.st-key-top_row [data-testid="stHorizontalBlock"] { gap: 13px; }
.panel-title { display: flex; align-items: center; gap: 14px; font-size: 22px;
    line-height: 30px; font-weight: 700; white-space: nowrap; }
.panel-subtitle { color: var(--muted); font-size: 16px; margin: 2px 0 17px; }

/* Uploader */
[data-testid="stFileUploaderDropzone"] {
    background: #F6F6F4; border: 1px dashed #BFC3BF; border-radius: 7px;
    min-height: 104px; padding: 16px 25px; display: flex; flex-direction: row;
    flex-wrap: wrap; align-items: center; justify-content: flex-start; gap: 11px;
}
[data-testid="stFileUploaderDropzone"] > span button {
    width: 122px; height: 44px; background: #FBFAF8; border: 1px solid #C9CCC9;
    border-radius: 6px; color: var(--ink);
}
[data-testid="stFileUploaderDropzone"] > span button * { display: none; }
[data-testid="stFileUploaderDropzone"] > span button::after {
    content: "Browse files"; font-size: 16px; font-weight: 600;
}
[data-testid="stFileUploaderDropzoneInstructions"] { display: none; }
[data-testid="stFileUploaderDropzone"]::after {
    content: "atau drag and drop file di sini"; font-size: 15px; color: var(--ink);
}
[data-testid="stFileUploaderDropzone"]:has([data-testid="stFileChips"])::after { display: none; }
.upload-note { color: var(--muted); font-size: 16px; margin-top: 12px; }
.st-key-upload_panel [data-testid="stRadio"] { margin-bottom: 12px; }
.st-key-upload_panel [data-testid="stRadio"] p { color: var(--ink); }

/* Hasil klasifikasi */
.result-grid { display: grid; grid-template-columns: minmax(0, 277px) minmax(0, 1fr);
    gap: 30px; margin-top: 13px; }
.preview { width: 100%; height: 253px; object-fit: cover; border-radius: 5px; }
.preview-empty { display: flex; align-items: center; justify-content: center;
    height: 253px; margin-top: 13px; text-align: center; color: var(--muted);
    border: 1px dashed #BFC3BF; border-radius: 6px; }
.result-side { margin-top: -10px; }
.prediction-box { background: var(--green-soft); border: 1px solid #CBE3CD;
    border-radius: 6px; padding: 10px 11px 9px; margin-bottom: 7px; }
.prediction-label { font-size: 18px; font-weight: 700; line-height: 24px; }
.prediction-value { font-size: 33px; font-weight: 800; line-height: 38px; }
.prediction-score { font-size: 17px; line-height: 24px; }
.prob-row { display: grid; grid-template-columns: 90px 1fr 34px; align-items: center;
    column-gap: 14px; height: 26px; font-size: 15px; padding: 0 1px; }
.prob-track { height: 9px; background: #E4E4E1; border-radius: 9px; overflow: hidden; }
.prob-fill { height: 100%; background: var(--green); border-radius: 9px; }

/* Rekomendasi */
/* Pengaturan pencarian */
.st-key-below [data-testid="stExpander"] {
    background: #F3F3F1 !important;
    border: 1px solid #DCDCD8 !important;
    border-radius: 7px !important;
}

.st-key-below [data-testid="stExpander"] summary {
    background: #F3F3F1 !important;
    color: #17432F !important;
    font-weight: 600 !important;
}

.st-key-below [data-testid="stExpander"] summary svg {
    color: #17432F !important;
    fill: #17432F !important;
}

/* Label pengaturan */
.st-key-below [data-testid="stWidgetLabel"] p {
    color: #263D32 !important;
    font-weight: 600 !important;
}

/* Input kata kunci */
.st-key-below [data-testid="stTextInput"] input {
    background: #FFFFFF !important;
    color: #17201B !important;
    border: 1px solid #C9CCC9 !important;
    border-radius: 7px !important;
}

.st-key-below [data-testid="stTextInput"] input::placeholder {
    color: #929A93 !important;
}

/* Slider */
.st-key-below [data-testid="stSlider"] [role="slider"] {
    background: #17432F !important;
    border-color: #17432F !important;
}

.st-key-below [data-testid="stSlider"] [data-baseweb="slider"] {
    color: #17432F !important;
}
.st-key-rec_panel .panel-title { padding-left: 9px; }
.filter-label { color: var(--muted); font-size: 16px; text-align: right; white-space: nowrap; }
.st-key-rec_panel [data-baseweb="select"] > div { background: #FBFAF8; border-color: #C9CCC9; }
.card-grid { display: grid; grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 16px; margin-top: 13px; }
.card { display: flex; flex-direction: column; border: 1px solid var(--line);
    border-radius: 6px; background: #FBFAF8; }
.card-photo { width: calc(100% + 2px) !important; margin: -1px -1px 0 !important;
    max-width: none !important; height: 128px !important; object-fit: cover !important; border-radius: 6px; }
.card-body { display: flex; flex-direction: column; flex: 1; padding: 11px 3px 12px 2px; }
.card-name { font-size: 17px; font-weight: 700; line-height: 24px;
    white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.card-country { display: flex; align-items: center; gap: 6px; font-size: 16px;
    line-height: 26px; color: var(--muted); }
.chip { display: inline-block; background: #CDEBD1; color: var(--green-dark);
    border-radius: 13px; padding: 1px 10px; margin: 4px 0 12px; font-size: 14px; }
.card-note { color: var(--muted); font-size: 13px; margin-top: auto; }
.maps-link { display: flex; align-items: center; gap: 6px; margin-top: auto; font-size: 14.5px; }
.maps-link span { color: #1565D8; text-decoration: underline; }
.rec-empty { padding: 60px 10px; text-align: center; color: var(--muted); }

.st-key-below { margin-top: 36px; gap: 12px; }

@media (max-width: 1300px) {
    .result-grid { grid-template-columns: minmax(0, 220px) minmax(0, 1fr); gap: 18px; }
    .card-grid { grid-template-columns: repeat(auto-fill, minmax(190px, 1fr)); }
}
@media (max-width: 800px) {
    [data-testid="stMainBlockContainer"] { padding: 40px 16px; }
    .result-grid { grid-template-columns: 1fr; }
    .result-side { margin-top: 0; }
    .page-title { font-size: 34px; line-height: 42px; }
    .top-nav { gap: 24px; }
    .brand-foot { position: static; margin-top: 30px; }
    .filter-label { text-align: left; }
}
/* Warna ikon toggle sidebar */
[data-testid="stIconMaterial"] {
    color: #17432F !important;
    opacity: 1 !important;
    -webkit-text-fill-color: #17432F !important;
}
/* Tombol collapse sidebar */
[data-testid="stSidebarCollapseButton"] button {
    opacity: 1 !important;
}

/* Pembungkus ikon */
[data-testid="stSidebarCollapseButton"] button span {
    color: #17432F !important;
    opacity: 1 !important;
}

/* Ikon panah */
[data-testid="stSidebarCollapseButton"] [data-testid="stIconMaterial"] {
    color: #17432F !important;
    -webkit-text-fill-color: #17432F !important;
    opacity: 1 !important;
}
</style>
    """
)


# ----------------------------------------------------------------------
# Loader model dan data
# ----------------------------------------------------------------------
@st.cache_resource(show_spinner="Memuat model klasifikasi...")
def get_classifier(model_name: str, mtime: float):
    # mtime ikut jadi kunci cache: model yang dilatih ulang otomatis dimuat lagi.
    from src.classifier import SceneClassifier
    return SceneClassifier(model_name=model_name)


def model_available(model_name: str) -> bool:
    return Path(config.MODELS[model_name]).is_file()


@st.cache_resource(show_spinner="Membangun indeks TF-IDF...")
def get_recommender(csv_path: str, mtime: float):
    raw = load_places(csv_path)
    problems = [
        key for key, ok in check_configured_columns(raw).items()
        if not ok and key == "COL_NAME"
    ]
    if problems:
        raise KeyError(
            f"Kolom {problems} di config.py tidak cocok dengan CSV. "
            f"Kolom CSV: {list(raw.columns)}"
        )
    return PlaceRecommender(prepare_places(raw))


# ----------------------------------------------------------------------
# Sidebar
# ----------------------------------------------------------------------


logo_path = Path(__file__).resolve().parent.parent / "assets" / "logo uap1.svg"
with open(logo_path, "r", encoding="utf-8") as f:
    svg_content = f.read()

LOGO = (
    "data:image/svg+xml;base64,"
    + base64.b64encode(svg_content.encode("utf-8")).decode()
)

with st.sidebar:
    html(
        f'<div class="brand"><img src="{LOGO}" width="200" height="100" alt="">'
        '<div class="brand-title">Tourism<br>Recommender</div></div>'
    )
    html(
        '<div class="side-nav">'
        f'<a href="#beranda" target="_self">{icon("home", "#4A524D", 25)}Beranda</a>'
        f'<a href="#eksplorasi" target="_self">{icon("search", "#4A524D", 25)}Eksplorasi</a>'
        f'<a href="#tentang" target="_self">{icon("info", "#4A524D", 25)}Tentang</a>'
        '</div>'
    )
    html('<div class="brand-foot">UAP - Machine Learning<br>Informatika 2026</div>')


# ----------------------------------------------------------------------
# Pemeriksaan sumber daya
# ----------------------------------------------------------------------
model_ok = any(model_available(name) for name in config.MODELS)
csv_ok = Path(config.TOURISM_CSV_PATH).exists()
if not model_ok:
    st.error(
        f"Belum ada model di `{config.MODEL_DIR}`. "
        "Jalankan notebook training terlebih dahulu."
    )
if not csv_ok:
    st.error(f"Dataset belum ditemukan di `{config.TOURISM_CSV_PATH}`.")
if not (model_ok and csv_ok):
    st.stop()

try:
    recommender = get_recommender(
        str(config.TOURISM_CSV_PATH),
        Path(config.TOURISM_CSV_PATH).stat().st_mtime,
    )
except Exception as exc:
    st.error(f"Gagal memuat sumber daya: {exc}")
    st.stop()

countries = ["Semua Negara"] + recommender.countries()
configured_default = getattr(config, "DEFAULT_COUNTRY_FILTER", None)
default_idx = countries.index(configured_default) if configured_default in countries else 0


# ----------------------------------------------------------------------
# Header
# ----------------------------------------------------------------------
html('<div id="beranda"></div>'
     '<div class="top-nav">'
     '<a href="#beranda" target="_self">Beranda</a>'
     '<a href="#eksplorasi" target="_self">Eksplorasi</a>'
     '<a href="#tentang" target="_self">Tentang</a>'
     '</div>'
     '<div class="page-title">Tourism Recommender</div>'
     '<div class="intro-text">Unggah gambar destinasi atau objek wisata, '
     'lalu dapatkan hasil klasifikasi dan rekomendasinya!</div>')


# ----------------------------------------------------------------------
# Upload dan hasil klasifikasi
# ----------------------------------------------------------------------
uploaded_image = None
uploaded_files = []
predictions = []
classifier = None

with st.container(key="top_row"):
    upload_col, result_col = st.columns([460, 734])

    with upload_col:
        with st.container(border=True, key="upload_panel"):
            html(
                f'<div class="panel-title">{icon("cloud", "#17201B", 36)}Upload Gambar</div>'
                '<div class="panel-subtitle">Pilih gambar destinasi wisata dari perangkat Anda</div>'
            )
            model_choice = st.radio(
                "Model klasifikasi",
                list(config.MODELS),
                format_func=lambda name: (
                    name if model_available(name) else f"{name} (belum dilatih)"
                ),
                horizontal=True,
                key="model_choice",
            )
            uploaded_files = st.file_uploader(
                "Unggah gambar",
                type=["jpg", "jpeg", "png", "zip"],
                max_upload_size=MAX_UPLOAD_MB,
                accept_multiple_files=True,
                label_visibility="collapsed",
)
            html('<div class="upload-note">Format: JPG, JPEG, ZIP, PNG &nbsp;|&nbsp; '
                 f'Maksimal: {MAX_UPLOAD_MB}MB</div>')
    if uploaded_files:
        image_count = sum(
            1 for file in uploaded_files
            if file.name.lower().endswith((".jpg", ".jpeg", ".png"))
        )
        zip_count = sum(
            1 for file in uploaded_files
            if file.name.lower().endswith(".zip")
        )

        st.caption(
            f"{image_count} gambar langsung dan {zip_count} file ZIP dipilih."
        )

with result_col:
    with st.container(border=True, key="result_panel"):
        html(
            f'<div class="panel-title">'
            f'{icon("chart", "#17432F", 25)}'
            f'Hasil Klasifikasi</div>'
        )

        # Model dimuat setelah dipilih; tidak ada pengalihan diam-diam ke model lain.
        if model_available(model_choice):
            try:
                classifier = get_classifier(
                    model_choice,
                    Path(config.MODELS[model_choice]).stat().st_mtime,
                )
                html(f'<div class="panel-subtitle">Model: {model_choice}</div>')
            except Exception as exc:
                st.error(f"Gagal memuat model {model_choice}: {exc}")
        else:
            st.warning(
                f"Model {model_choice} belum tersedia. Jalankan "
                f"`{config.TRAINING_NOTEBOOKS[model_choice]}` terlebih dahulu, "
                "atau pilih model lain."
            )

        if uploaded_files and classifier is not None:
            image_inputs = []

            for uploaded_file in uploaded_files:
                try:
                    if uploaded_file.name.lower().endswith(".zip"):
                        zip_image_count = 0

                        zip_bytes = uploaded_file.getvalue()

                        with zipfile.ZipFile(BytesIO(zip_bytes)) as zip_file:
                            for file_info in zip_file.infolist():
                                if file_info.is_dir():
                                    continue

                                filename = file_info.filename

                                if filename.lower().endswith(
                                    (".jpg", ".jpeg", ".png")
                                ):
                                    image_data = zip_file.read(file_info)

                                    image_inputs.append((
                                        filename,
                                        image_data
                                    ))

                                    zip_image_count += 1

                        if zip_image_count == 0:
                            st.warning(
                                f"ZIP {uploaded_file.name} tidak berisi "
                                "gambar JPG, JPEG, atau PNG."
                            )

                    else:
                        image_inputs.append((
                            uploaded_file.name,
                            uploaded_file.getvalue()
                        ))

                except zipfile.BadZipFile:
                    st.error(
                        f"File {uploaded_file.name} bukan ZIP yang valid."
                    )

                except Exception as exc:
                    st.error(
                        f"Gagal membaca {uploaded_file.name}: {exc}"
                    )
            if image_inputs:
                with st.spinner("Model sedang menganalisis semua gambar..."):
                    for filename, image_data in image_inputs:
                        try:
                            image = Image.open(
                                BytesIO(image_data)
                            ).convert("RGB")

                            result = classifier.predict(image)

                            predictions.append({
                                "filename": filename,
                                "image": image,
                                "prediction": result
                            })

                        except Exception as exc:
                            st.error(
                                f"Gagal memproses {filename}: {exc}"
                            )

            if not predictions:
                html(
                    '<div class="preview-empty"><div><b>Belum ada gambar</b><br>'
                    'Hasil prediksi akan muncul setelah gambar diunggah.'
                    '</div></div>'
                )

            else:
                for item in predictions:
                    prediction = item["prediction"]

                    confidence = float(prediction["confidence"])
                    label = str(prediction["label"]).capitalize()

                    rows = ""
                    ranked = sorted(
                        prediction["probabilities"].items(),
                        key=lambda item: float(item[1]),
                        reverse=True
                    )

                    for class_name, value in ranked:
                        value = float(value)
                        width = max(0.0, min(value, 1.0)) * 100

                        rows += (
                            f'<div class="prob-row">'
                            f'<span>{escape(str(class_name).capitalize())}</span>'
                            f'<div class="prob-track">'
                            f'<div class="prob-fill" style="width:{width:.1f}%">'
                            f'</div></div>'
                            f'<span>{value:.2f}</span></div>'
                        )

                    html(
                        '<div class="result-grid">'
                        f'<img class="preview" '
                        f'src="{image_data_uri(item["image"])}" '
                        f'alt="{escape(item["filename"])}">'
                        '<div class="result-side">'
                        '<div class="prediction-box">'
                        f'<div class="prediction-label">'
                        f'{escape(item["filename"])}</div>'
                        f'<div class="prediction-value">{escape(label)}</div>'
                        f'<div class="prediction-score">'
                        f'Confidence: {confidence:.2f}</div>'
                        f'</div>{rows}</div></div>'
                    )

                    if confidence < 0.6:
                        st.warning(
                            f"Confidence gambar {item['filename']} "
                            f"cukup rendah."
                        )

# ----------------------------------------------------------------------
# Rekomendasi
# ----------------------------------------------------------------------
# Nilai pengaturan dibaca dari session_state karena widgetnya berada di bawah.
top_n = st.session_state.get("top_n", 5)
extra = st.session_state.get("extra", "")
recs = None

all_recs = []

html('<div id="eksplorasi"></div>')
with st.container(border=True, key="rec_panel"):
    title_col, label_col, filter_col = st.columns(
        [4.4, 0.8, 0.95],
        vertical_alignment="center"
    )

    with title_col:
        html(
            f'<div class="panel-title">'
            f'{icon("pin", "#17432F", 29)}'
            f'Rekomendasi Destinasi</div>'
        )

    with label_col:
        html('<div class="filter-label">Filter Negara:</div>')

    with filter_col:
        country_choice = st.selectbox(
            "Filter Negara",
            countries,
            index=default_idx,
            label_visibility="collapsed"
        )

    country_filter = (
        None if country_choice == "Semua Negara" else country_choice
    )

    if not predictions:
        html(
            '<div class="rec-empty">'
            'Rekomendasi akan ditampilkan setelah gambar '
            'berhasil diklasifikasikan.</div>'
        )

    else:
        for item in predictions:
            prediction = item["prediction"]

            st.markdown(f"**{item['filename']}**")
            st.caption(
                f"Kategori gambar: {prediction['label'].capitalize()}"
            )

            recs = recommender.recommend_from_class(
                prediction["label"],
                top_n=top_n,
                country=country_filter,
                extra_keywords=extra
            )

            all_recs.append({
                "filename": item["filename"],
                "label": prediction["label"],
                "recs": recs
            })

            if recs.empty:
                st.warning(
                    f"Tidak ada destinasi yang cocok untuk "
                    f"{item['filename']}."
                )
            else:
                photos = find_photos(recs)

                cards = "".join(
                    destination_card(row, url)
                    for (_, row), url in zip(
                        recs.iterrows(), photos
                    )
                )

                html(f'<div class="card-grid">{cards}</div>')

            st.divider()


# ----------------------------------------------------------------------
# Bagian tambahan (di bawah layar utama)
# ----------------------------------------------------------------------
with st.container(key="below"):
    with st.expander("Pengaturan pencarian"):
        st.slider("Jumlah destinasi", 3, 20, 5, key="top_n")
        st.text_input("Kata kunci tambahan", key="extra",
                      placeholder="Contoh: beach, museum, nature")

if all_recs:
    for item in all_recs:
        recs = item["recs"]

        if recs.empty:
            continue

        with st.expander(
            f"Informasi pencarian - {item['filename']}"
        ):
            st.write(f"Model klasifikasi: {model_choice}")
            st.write("Query TF-IDF:")
            st.code(
                recommender.query_for_class(item["label"])
            )

            st.write(f"Filter negara: {country_choice}")

            if extra.strip():
                st.write(f"Kata kunci tambahan: {extra}")

            if USE_WIKIPEDIA_PHOTOS:
                st.write(
                    "Foto yang tidak ada di dataset "
                    "diambil dari Wikipedia."
                )

            st.dataframe(
                recs["data_source"].value_counts().rename(
                    "Jumlah destinasi"
                )
            )

        with st.expander(
            f"Lihat hasil dalam tabel - {item['filename']}"
        ):
            table = recs.rename(columns={
                "name": "Nama Destinasi",
                "country": "Negara",
                "category": "Kategori",
                "description": "Deskripsi",
                "similarity": "Skor Kemiripan",
                "data_source": "Sumber Data",
            })

            st.dataframe(table, hide_index=True)

html('<div id="tentang"></div>')
st.divider()
st.header("Tentang Tourism Recommender")

st.write(
    "Tourism Recommender merupakan aplikasi berbasis Machine Learning "
    "yang dikembangkan untuk membantu pengguna menemukan referensi "
    "destinasi wisata berdasarkan gambar yang diunggah. Aplikasi ini "
    "menyediakan dua model, MobileNetV2 dan ResNet50, untuk mengenali kategori pemandangan, "
    "seperti bangunan, hutan, gunung, laut, dan jalanan. Hasil klasifikasi "
    "tersebut kemudian digunakan untuk mencari destinasi wisata yang "
    "relevan melalui metode TF-IDF dan Cosine Similarity."
)

st.write(
    "Dataset yang digunakan merupakan gabungan dari Audiala dan "
    "Kaggle Indonesia Tourism, sehingga rekomendasi yang tersedia "
    "mencakup berbagai destinasi dari dalam maupun luar negeri. "
    "Aplikasi ini dikembangkan menggunakan Python dan Streamlit "
    "sebagai penerapan Machine Learning dalam klasifikasi gambar "
    "dan sistem rekomendasi wisata."

    )
st.caption("Tourism Recommender · UAP Machine Learning · Informatika 2026")
