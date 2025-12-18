# Prediksi Penjualan Produk Digital - My Fastbiller
## Menggunakan Long Short-Term Memory (LSTM)

Proyek skripsi untuk memprediksi penjualan produk digital (pulsa, token PLN, e-wallet, top-up game) menggunakan model LSTM multi-horizon.

---

## Struktur Folder

```
C:\Kodingan Skripsi2\
│
├── Analisis Tambahan/          # Analisis khusus untuk Bab IV
│   ├── analyze_feature_importance.py
│   ├── evaluate_intermittent.py
│   └── experiment_aggregation.py
│
├── data/
│   ├── raw/                    # Data mentah JSON dari Telegram
│   │   └── result.json         # Export chat Telegram (input awal)
│   │
│   ├── processed/              # Hasil ekstraksi transaksi
│   │   ├── transaksi_final.xlsx
│   │   └── transaksi_final2.xlsx
│   │
│   └── final/                  # Dataset time series siap modeling
│       ├── ts_total.csv                # Agregasi harian total
│       ├── ts_total_features.csv       # Dengan fitur engineering
│       ├── ts_per_kode_*.csv           # Per kode transaksi
│       ├── ts_per_kategori_*.csv       # Per kategori produk
│       └── agregasi_lengkap.xlsx       # Gabungan semua agregasi
│
├── models/                     # Model tersimpan
│   ├── lstm_model_h1.keras     # Model horizon 1 hari
│   ├── lstm_model_h7.keras     # Model horizon 7 hari
│   ├── lstm_model_h30.keras    # Model horizon 30 hari
│   ├── lstm_data_h*.pkl        # Data preprocessed per horizon
│   └── metrics_all_horizons.pkl
│
├── reports/                    # Hasil analisis & visualisasi
│   ├── 12_multi_horizon_training.png
│   ├── 13_multi_horizon_predictions.png
│   ├── 14_feature_importance.png
│   ├── 15_intermittent_evaluation.png
│   ├── 16_aggregation_experiment.png
│   ├── feature_importance_results.csv
│   ├── intermittent_evaluation_results.csv
│   └── aggregation_experiment_results.csv
│
├── notebooks/                  # Jupyter notebooks untuk EDA
│
└── [SCRIPTS UTAMA]
    ├── ekstraksi_transaksi.py
    ├── agregasi_time_series.py
    ├── prepare_lstm_data.py
    └── train_lstm.py
```

---

## Daftar Script & Urutan Eksekusi

### 1. WAJIB DIJALANKAN BERURUTAN (Root Directory):

| No | Script | Fungsi | Input | Output |
|----|--------|--------|-------|--------|
| 1 | `ekstraksi_transaksi.py` | Ekstraksi data transaksi dari JSON Telegram | `data/raw/result.json` | `data/processed/transaksi_final.xlsx` |
| 2 | `agregasi_time_series.py` | Agregasi data menjadi time series harian | `data/processed/transaksi_final*.xlsx` | `data/final/ts_*.csv` |
| 3 | `prepare_lstm_data.py` | Feature engineering & persiapan data LSTM | `data/final/ts_total.csv` | `models/lstm_data_h*.pkl` |
| 4 | `train_lstm.py` | Training model LSTM multi-horizon | `models/lstm_data_h*.pkl` | `models/lstm_model_h*.keras` |

### 2. ANALISIS TAMBAHAN (Folder: `Analisis Tambahan/`):

| No | Script | Fungsi | Prasyarat | Output |
|----|--------|--------|-----------|--------|
| 5 | `analyze_feature_importance.py` | Analisis fitur paling berpengaruh | Script 1-4 selesai | `reports/14_feature_importance.png` |
| 6 | `evaluate_intermittent.py` | Evaluasi performa pada zero vs non-zero demand | Script 1-4 selesai | `reports/15_intermittent_evaluation.png` |
| 7 | `experiment_aggregation.py` | Eksperimen agregasi harian/3-hari/mingguan | Script 1-2 selesai | `reports/16_aggregation_experiment.png` |

---

## Panduan Lengkap Eksekusi

### Langkah 0: Persiapan Environment
```bash
pip install -r requirements.txt
```

**Dependencies utama:**
- pandas, numpy
- scikit-learn
- tensorflow / keras
- matplotlib, seaborn
- openpyxl

---

### Langkah 1: Ekstraksi Transaksi
**Script:** `ekstraksi_transaksi.py`
**Cara menjalankan:** `python ekstraksi_transaksi.py`
**Fungsi:** Membaca `data/raw/result.json` dan mengekstrak transaksi sukses ke `data/processed/transaksi_final.xlsx`.

---

### Langkah 2: Agregasi Time Series
**Script:** `agregasi_time_series.py`
**Cara menjalankan:** `python agregasi_time_series.py`
**Fungsi:** Mengubah data transaksi menjadi format time series harian di `data/final/ts_total.csv`.

---

### Langkah 3: Persiapan Data LSTM
**Script:** `prepare_lstm_data.py`
**Cara menjalankan:** `python prepare_lstm_data.py`
**Fungsi:** Feature engineering (42 fitur) dan normalisasi data. Menghasilkan file `.pkl` di folder `models/`.

---

### Langkah 4: Training Model LSTM
**Script:** `train_lstm.py`
**Cara menjalankan:** `python train_lstm.py`
**Fungsi:** Melatih model LSTM untuk horizon 1, 7, dan 30 hari. Menghasilkan file `.keras` di folder `models/`.

---

### Langkah 5-7: Analisis Tambahan
Jalankan script ini untuk mendapatkan materi pembahasan Bab IV Skripsi:

**Feature Importance:**
```bash
python "Analisis Tambahan/analyze_feature_importance.py"
```

**Evaluasi Intermittent:**
```bash
python "Analisis Tambahan/evaluate_intermittent.py"
```

**Eksperimen Agregasi:**
```bash
python "Analisis Tambahan/experiment_aggregation.py"
```

---

## Informasi Dataset
- **Sumber**: Log transaksi My Fastbiller via Telegram.
- **Periode**: ~2 tahun.
- **Karakteristik**: Intermittent demand (101 hari tanpa transaksi).

---

## Author
Skripsi - Program Studi Informatika
