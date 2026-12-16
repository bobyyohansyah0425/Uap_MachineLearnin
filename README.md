# Klasifikasi Pemandangan & Rekomendasi Destinasi Wisata

**Implementasi MobileNetV2 dan Content-Based Filtering untuk Klasifikasi Pemandangan dan Rekomendasi Destinasi Wisata**

Aplikasi web (Streamlit) yang:
1. menerima unggahan gambar pemandangan,
2. mengklasifikasikannya ke 6 kelas (`buildings, forest, glacier, mountain, sea, street`) dengan MobileNetV2 transfer learning,
3. menampilkan prediksi + confidence score,
4. merekomendasikan destinasi wisata dari dataset Audiala Places memakai TF-IDF + Cosine Similarity.

## Struktur Folder

```
tourism-recommender/
├── config.py                      <- EDIT DI SINI: path dataset & nama kolom
├── requirements.txt
├── README.md
├── app/
│   └── streamlit_app.py           <- aplikasi web
├── src/
│   ├── preprocessing.py           <- baca, inspeksi, bersihkan CSV Audiala
│   ├── recommender.py             <- TF-IDF + cosine similarity
│   └── classifier.py              <- inferensi MobileNetV2
├── notebooks/
│   └── training_mobilenetv2.ipynb <- training model
├── models/                        <- hasil training (dibuat oleh notebook)
└── data/
    ├── intel/train/<6 kelas>/     <- gambar training
    ├── intel/test/<6 kelas>/      <- gambar test
    └── audiala/audiala_places.csv <- CSV destinasi
```

## Instalasi di Windows

Gunakan **Python 3.10–3.12** (64-bit). TensorFlow belum mendukung semua versi Python terbaru; cek dengan `python --version`.

Buka **Command Prompt** atau **PowerShell** di folder proyek:

```bat
cd tourism-recommender
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Jika PowerShell menolak mengaktifkan venv, jalankan sekali:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

> TensorFlow versi 2.11+ di Windows native hanya berjalan di CPU. Training lebih cepat dengan Google Colab (GPU) atau WSL2. Setelah training di Colab, salin `mobilenetv2_intel.keras` dan `class_names.json` ke folder `models/`.

## Langkah 1 — Siapkan dataset

**Intel Image Classification** (Kaggle). Susun menjadi:

```
data/intel/train/buildings, forest, glacier, mountain, sea, street
data/intel/test/buildings,  forest, glacier, mountain, sea, street
```

Dataset asli Kaggle bertingkat (`seg_train/seg_train/<kelas>`). Anda bisa menyalin isinya ke struktur di atas, atau langsung mengarahkan `INTEL_TRAIN_DIR` dan `INTEL_TEST_DIR` di `config.py` ke folder yang berisi 6 subfolder kelas. Folder `seg_pred` tidak dipakai.

**Audiala Places.** Letakkan CSV di `data/audiala/audiala_places.csv` (atau ubah `AUDIALA_CSV_PATH`).

## Langkah 2 — Periksa CSV Audiala dan sesuaikan kolom

```bat
python -m src.preprocessing
```

Perintah ini mencetak jumlah baris, daftar kolom, tipe data, jumlah nilai kosong, dan contoh isi. Lalu buka `config.py` dan isi bagian **KOLOM AUDIALA**:

| Variabel di config.py | Fungsi |
|---|---|
| `COL_NAME` | nama tempat wisata (wajib) |
| `COL_DESCRIPTION` | deskripsi (wajib) |
| `COL_COUNTRY` | negara |
| `COL_CATEGORY` | kategori (boleh `None`) |
| `TEXT_COLUMNS_FOR_TFIDF` | kolom yang digabung untuk TF-IDF |

Nilai bawaan (`name`, `country`, dst.) hanyalah placeholder. Jalankan ulang `python -m src.preprocessing`; bagian "Pemeriksaan kolom" harus menampilkan semua `OK`. Jika CSV memakai `;` atau encoding lain, ubah `CSV_SEPARATOR` dan `CSV_ENCODING`.

Jika deskripsi Audiala bukan bahasa Inggris, ubah kata kunci di `CLASS_QUERIES`.

## Langkah 3 — Training model

```bat
jupyter notebook notebooks\training_mobilenetv2.ipynb
```

Pilih **Kernel → Restart & Run All**. Notebook akan memeriksa struktur dataset, melatih head, lalu fine-tuning, mengevaluasi (classification report + confusion matrix), dan menyimpan:

- `models/mobilenetv2_intel.keras`
- `models/class_names.json`

## Langkah 4 — Jalankan aplikasi

Dari folder root proyek (venv aktif):

```bat
streamlit run app\streamlit_app.py
```

Browser terbuka di `http://localhost:8501`. Unggah gambar, lihat prediksi dan rekomendasi.

## Cara kerja rekomendasi

1. Kelas hasil prediksi (mis. `sea`) diubah menjadi query teks dari `CLASS_QUERIES`.
2. Teks gabungan setiap destinasi (kolom di `TEXT_COLUMNS_FOR_TFIDF`) di-vektorisasi TF-IDF (unigram + bigram).
3. Query di-vektorisasi dengan vectorizer yang sama, lalu dihitung cosine similarity ke seluruh destinasi.
4. Top-N destinasi dengan skor tertinggi ditampilkan (nama, negara, kategori, deskripsi). Filter negara dan kata kunci tambahan tersedia di sidebar.

## Pemecahan masalah

| Masalah | Solusi |
|---|---|
| `Model belum ditemukan` | Jalankan notebook training dulu |
| `KeyError: Kolom wajib ... tidak ditemukan` | Samakan nama kolom di `config.py` dengan header CSV |
| `UnicodeDecodeError` saat baca CSV | Ubah `CSV_ENCODING` (mis. `latin-1`) |
| Rekomendasi kosong | Deskripsi bukan bahasa Inggris atau terlalu pendek; sesuaikan `CLASS_QUERIES` |
| `ModuleNotFoundError: config` | Jalankan perintah dari folder root proyek |
| Error instalasi TensorFlow | Pastikan Python 3.10–3.12 64-bit |
