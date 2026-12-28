# Klasifikasi Pemandangan & Rekomendasi Destinasi Wisata

**Implementasi MobileNetV2, ResNet50, dan Content-Based Filtering untuk Klasifikasi Pemandangan dan Rekomendasi Destinasi Wisata**

Aplikasi web (Streamlit) yang:
1. menerima unggahan gambar pemandangan (satu atau banyak gambar, termasuk ZIP),
2. mengklasifikasikannya ke 6 kelas (`buildings, forest, glacier, mountain, sea, street`) dengan model transfer learning pilihan pengguna: **MobileNetV2** atau **ResNet50**,
3. menampilkan prediksi + confidence score,
4. merekomendasikan destinasi wisata dari dataset Audiala Places memakai TF-IDF + Cosine Similarity.

## Struktur Folder

```
├── config.py                      <- path dataset, path model, parameter
├── requirements.txt
├── app/streamlit_app.py           <- aplikasi web
├── src/
│   ├── classifier.py              <- inferensi MobileNetV2 / ResNet50
│   ├── evaluate.py                <- perbandingan kedua model
│   ├── preprocessing.py           <- baca dan bersihkan CSV destinasi
│   ├── preprocessing_kaggle.py    <- bersihkan CSV Kaggle
│   ├── combine_datasets.py        <- gabungkan Audiala + Kaggle
│   └── recommender.py             <- TF-IDF + cosine similarity
├── notebooks/
│   ├── training_mobilenetv2.ipynb
│   └── training_resnet50.ipynb
├── models/                        <- model hasil training
├── reports/                       <- hasil evaluasi (dibuat otomatis)
└── data/                          <- tidak ikut di Git
    ├── intel/train/seg_train/<6 kelas>/
    ├── intel/test/seg_test/seg_test/<6 kelas>/
    ├── audiala/audiala_places.csv
    ├── kaggle_tourism/tourism_with_id.csv
    └── combined_tourism.csv       <- dipakai aplikasi
```

## Instalasi di Windows

Gunakan **Python 3.11–3.13** (64-bit).

```bat
python -m venv venv
venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Jika PowerShell menolak mengaktifkan venv, jalankan sekali:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

> TensorFlow 2.11+ di Windows native hanya berjalan di CPU. Untuk ResNet50 disarankan memakai GPU (Google Colab atau WSL2).

## Langkah 1 — Siapkan dataset

**Intel Image Classification** (Kaggle: `puneet6060/intel-image-classification`), susun sesuai struktur di atas. Folder `seg_pred` tidak dipakai. Lokasi bisa diubah lewat `INTEL_TRAIN_DIR` dan `INTEL_TEST_DIR` di `config.py`.

**Data destinasi.** Jika `data/combined_tourism.csv` belum ada:

```bat
python -m src.preprocessing_kaggle
python -m src.combine_datasets
python -m src.preprocessing
```

## Langkah 2 — Training model

Model MobileNetV2 (`models/mobilenetv2_intel.keras`) sudah tersedia. **ResNet50 harus dilatih sendiri:**

```bat
jupyter notebook notebooks\training_resnet50.ipynb
```

Pilih **Kernel → Restart & Run All**. Hasilnya `models/resnet50_intel.keras`, yang baru dibuat setelah training selesai. Ukurannya sekitar 95 MB: masih di bawah batas 100 MiB GitHub, tetapi GitHub akan memberi peringatan (pertimbangkan Git LFS).

### Training di Google Colab (GPU)

Push perubahan ke GitHub, buka `training_resnet50.ipynb` di Colab, pilih runtime GPU, lalu jalankan sel berikut **sebelum** sel notebook:

```python
!pip install -q tensorflow[and-cuda]==2.22.0 keras==3.16.0
```

Restart runtime (**Runtime → Restart session**), kemudian:

```python
!git clone https://github.com/bobyyohansyah0425/Uap_MachineLearnin.git
%cd Uap_MachineLearnin
# Unggah dulu intel.zip (unduhan dari Kaggle) ke /content
!unzip -q /content/intel.zip -d /content/raw
!mkdir -p data/intel/train data/intel/test
!mv /content/raw/seg_train/seg_train data/intel/train/seg_train
!mv /content/raw/seg_test data/intel/test/seg_test
```

Setelah selesai, unduh `models/resnet50_intel.keras` dan folder `reports/`, lalu salin ke proyek di komputer Anda. Pastikan `tf.config.list_physical_devices("GPU")` tidak kosong sebelum training.

## Preprocessing tiap model

Keduanya menerima gambar RGB 224×224 bernilai 0–255. `preprocess_input` tertanam di dalam file model, jadi jangan dinormalisasi lagi.

| Model | preprocess_input | Fine-tuning mulai layer |
|---|---|---|
| MobileNetV2 | skala ke [-1, 1] | 100 |
| ResNet50 | RGB→BGR, dikurangi rata-rata ImageNet | 143 (blok `conv5`) |

Hal lain sama: seed 42, train/validation 85/15 dari `seg_train`, test dari `seg_test`, augmentasi, head, callbacks, batch 32, dan maksimal 8 + 8 epoch.

## Langkah 3 — Evaluasi dan perbandingan

```bat
python -m src.evaluate
```

(Juga dijalankan otomatis di akhir notebook ResNet50.) Hasil di folder `reports/`:

- `comparison.csv` — accuracy, precision, recall, F1 (macro dan weighted), waktu inferensi, waktu training, ukuran model
- `evaluation.json` — metrik per kelas dan confusion matrix
- `confusion_matrix.png`

**Tentang waktu training:** angka MobileNetV2 diambil dari log training asli (CPU Windows, 16 epoch, 3.649 detik ≈ 61 menit). Jika ResNet50 dilatih di perangkat lain, kedua angka tidak bisa dibandingkan langsung. Untuk perbandingan adil, set `RETIME_MOBILENETV2 = True` di notebook ResNet50; MobileNetV2 dilatih ulang hanya untuk diukur waktunya, model aplikasi tidak berubah.

Waktu inferensi diukur di perangkat yang menjalankan evaluasi, satu gambar per panggilan.

## Langkah 4 — Jalankan aplikasi

```bat
streamlit run app\streamlit_app.py
```

Buka `http://localhost:8501`, pilih **Model klasifikasi**, lalu unggah gambar atau ZIP. Jika `resnet50_intel.keras` belum ada, pilihan tersebut diberi tanda "(belum dilatih)".

## Cara kerja rekomendasi

1. Kelas hasil prediksi (mis. `sea`) diubah menjadi query teks dari `CLASS_QUERIES`.
2. Teks gabungan setiap destinasi (kolom di `TEXT_COLUMNS_FOR_TFIDF`) di-vektorisasi TF-IDF (unigram + bigram).
3. Query di-vektorisasi dengan vectorizer yang sama, lalu dihitung cosine similarity ke seluruh destinasi.
4. Top-N destinasi dengan skor tertinggi ditampilkan (nama, negara, kategori, deskripsi). Filter negara dan kata kunci tambahan tersedia di sidebar.

## Pemecahan masalah

| Masalah | Solusi |
|---|---|
| `ResNet50 (belum dilatih)` | Jalankan notebook training ResNet50, lalu muat ulang halaman |
| Gagal memuat model hasil Colab | Samakan versi `tensorflow` dan `keras` dengan `requirements.txt` |
| Gagal mengunduh bobot ImageNet | Training butuh koneksi internet |
| `Dataset belum ditemukan` | Buat `data/combined_tourism.csv` (Langkah 1) |
| `ModuleNotFoundError: config` | Jalankan perintah dari folder root proyek |
| Error instalasi TensorFlow | Pastikan Python 3.11–3.13 64-bit |
