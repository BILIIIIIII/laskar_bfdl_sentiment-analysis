# SentiScrape

Pipeline analisis sentimen untuk ulasan aplikasi Google Play. Notebook pertama menangani pengumpulan data dan pelabelan polaritas, sedangkan notebook kedua membersihkan teks, melakukan rekayasa fitur, dan melatih model Keras berbasis LSTM untuk klasifikasi positif vs netral.

## 1. Identifikasi Proyek

### Judul Proyek

Pipeline Analisis Sentimen Ulasan Aplikasi Google Play.

### Deskripsi Singkat

Mengotomatiskan pengambilan lebih dari 5.000 ulasan aplikasi, melakukan pembersihan bahasa Indonesia serta Inggris, memberi label sentimen menggunakan skor polaritas heuristik, dan melatih model deep learning untuk memprediksi sentimen ulasan baru.

### Pengantar

Repositori ini memecahkan kebutuhan monitoring opini pengguna dengan pendekatan batch. Seluruh alur dapat dijalankan ulang sehingga cocok untuk eksperimen model lanjutan maupun re-scrape berkala.

### Fitur Utama

- Scraping Google Play (`BFDL_scraping_Sentiment_Analysis.ipynb`) menggunakan `google-play-scraper` untuk menarik ulasan terbaru sebuah APP_ID (contoh: TikTok `com.ss.android.ugc.trill`).
- Preprocessing dasar di notebook scraping: membersihkan teks, menghitung polaritas sederhana, lalu menulis dataset mentah (`data/raw_reviews.csv`) dan dataset berlabel (`data/labeled_reviews_for_model.csv`).
- Pembersihan NLP lanjutan (`BFDL_training_model_Sentiment_Analysis.ipynb`): stopword removal, stemming, lemmatization, normalisasi slang, penghapusan emoji, emoticon, URL, dan HTML.
- Tokenisasi serta padding menggunakan `Tokenizer` dan `pad_sequences` Keras.
- Model deep learning: arsitektur Embedding + LSTM + Dense klasifikasi biner dengan metrik akurasi dan laporan evaluasi.

---

## 2. Gambaran Arsitektur

### Tinjauan Tingkat Tinggi

Pipeline batch dua tahap yang dihubungkan oleh artefak CSV. Tahap 1 menjalankan scraping dan labeling. Tahap 2 mengkonsumsi dataset berlabel untuk training.

### Struktur Direktori

```xml
.
|-- BFDL_scraping_Sentiment_Analysis.ipynb       # Notebook Tahap 1
|-- BFDL_training_model_Sentiment_Analysis.ipynb # Notebook Tahap 2
|-- data/
|   |-- raw_reviews.csv                          # 5.000 baris mentah (11 kolom)
|   `-- labeled_reviews_for_model.csv            # 4.118 baris berlabel (3 kolom)
|-- requirements.txt                             # Lingkungan asal (lengkap)
|-- README.md
`-- .gitignore
```

### Diagram Alur

```mermaid
graph TD
    subgraph Tahap_1_Scraping
        A[Notebook 1] -->|Scrape| B[Google Play Store]
        A -->|Simpan| C[data/raw_reviews.csv]
        A -->|Label & Preprocess| D[data/labeled_reviews_for_model.csv]
    end
    subgraph Tahap_2_Training
        D --> E[Notebook 2]
        E --> F[Tokenizer + Padding]
        F --> G[Model LSTM]
        G --> H[Evaluasi & Model]
    end
```

---

## 3. Instalasi dan Pengaturan

### Prasyarat

- Python 3.10+ dan `pip`
- Jupyter Notebook atau VS Code
- Dependensi pada `requirements.txt` (utama: `google-play-scraper`, `pandas`, `numpy`, `nltk`, `tensorflow`, `keras`).

### Langkah Instalasi

1. Clone repo ini dan masuk ke direktori kerja.
2. Opsional: buat virtual environment `python -m venv .venv` lalu `.venv\\Scripts\\activate` pada Windows.
3. Pasang paket minimal yang dibutuhkan pipeline inti:

   ```bash
   pip install google-play-scraper pandas numpy nltk tensorflow keras scikit-learn tqdm
   ```

   Jalankan `pip install -r requirements.txt` hanya bila Anda perlu meniru lingkungan lengkap (mencakup GPU stack dan paket penelitian lain).
4. Unduh sumber daya NLTK yang diperlukan langsung dari notebook (`stopwords`, `punkt`, `wordnet`, dll).

---

## 4. Cara Menjalankan

1. Scraping dan labeling: buka `BFDL_scraping_Sentiment_Analysis.ipynb`, sesuaikan `APP_ID`, `NUM_REVIEWS`, `LANG`, dan `COUNTRY`, lalu jalankan semua sel. Output akan memperbarui `data/raw_reviews.csv` dan `data/labeled_reviews_for_model.csv`.
2. Training dan evaluasi: jalankan `BFDL_training_model_Sentiment_Analysis.ipynb` untuk melakukan pembersihan teks, tokenisasi, train/test split, pelatihan model Embedding + LSTM, serta penyimpanan model (`model.h5`) dan laporan metrik.

---

## 5. Artefak Data

| File | Dimensi | Deskripsi |
| --- | --- | --- |
| `data/raw_reviews.csv` | 5.000 x 11 | Ulasan mentah dari Play Store lengkap dengan metadata (score, timestamp, versi aplikasi, dan lain-lain). |
| `data/labeled_reviews_for_model.csv` | 4.118 x 3 | Konten ulasan yang sudah dipra-proses singkat dengan skor polaritas integer dan label biner (`positive` atau `neutral`). |

Catatan: CSV besar dipertahankan agar eksperimen reproducible. Pertimbangkan integrasi penyimpanan eksternal atau DVC bila ukuran dataset bertambah signifikan.

---

## 6. Model dan Evaluasi

- Arsitektur: Embedding -> SpatialDropout1D -> LSTM -> Dense(sigmoid) dengan loss `binary_crossentropy`.
- Tokenizer: `num_words=20000`, `oov_token="<OOV>"`, padding ke panjang maksimum 200 token.
- Pembagian data: 80 persen latih, 20 persen validasi/test (dapat diubah di notebook).
- Monitoring: callback EarlyStopping dan ModelCheckpoint untuk menyimpan bobot terbaik.

---

## 7. Rencana Pengembangan

1. Tambahkan pipeline MLOps (misalnya DVC atau MLflow) untuk mengelola dataset dan model.
2. Deploy model sebagai API inference ringan dengan FastAPI atau Cloud Run.
3. Kembangkan evaluasi multi-kelas (positif, netral, negatif) bila dataset mendukung.
