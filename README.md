# Prediksi Penjualan Produk Digital - My Fastbiller
## Menggunakan Long Short-Term Memory (LSTM)

Proyek skripsi untuk memprediksi penjualan produk digital (pulsa, token PLN, e-wallet, top-up game) menggunakan model LSTM multi-horizon.

---

## Struktur Folder

```
C:\Kodingan Skripsi2\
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
└── [SCRIPTS - Lihat bagian di bawah]
```

---

## Daftar Script & Urutan Eksekusi

### WAJIB DIJALANKAN BERURUTAN:

| No | Script | Fungsi | Input | Output |
|----|--------|--------|-------|--------|
| 1 | `ekstraksi_transaksi.py` | Ekstraksi data transaksi dari JSON Telegram | `data/raw/result.json` | `data/processed/transaksi_final.xlsx` |
| 2 | `agregasi_time_series.py` | Agregasi data menjadi time series harian | `data/processed/transaksi_final*.xlsx` | `data/final/ts_*.csv` |
| 3 | `prepare_lstm_data.py` | Feature engineering & persiapan data LSTM | `data/final/ts_total.csv` | `models/lstm_data_h*.pkl` |
| 4 | `train_lstm.py` | Training model LSTM multi-horizon | `models/lstm_data_h*.pkl` | `models/lstm_model_h*.keras` |

### OPSIONAL (Analisis Tambahan):

| No | Script | Fungsi | Prasyarat | Output |
|----|--------|--------|-----------|--------|
| 5 | `analyze_feature_importance.py` | Analisis fitur paling berpengaruh | Script 1-4 selesai | `reports/14_feature_importance.png` |
| 6 | `evaluate_intermittent.py` | Evaluasi performa pada zero vs non-zero demand | Script 1-4 selesai | `reports/15_intermittent_evaluation.png` |
| 7 | `experiment_aggregation.py` | Eksperimen agregasi harian/3-hari/mingguan | Script 1-2 selesai | `reports/16_aggregation_experiment.png` |

---

## Panduan Lengkap Eksekusi

### Langkah 0: Persiapan Environment

```bash
# Install dependencies
pip install -r requirements.txt
```

**Dependencies utama:**
- pandas, numpy
- scikit-learn
- tensorflow / keras
- matplotlib, seaborn
- openpyxl (untuk Excel)

---

### Langkah 1: Ekstraksi Transaksi

**Script:** `ekstraksi_transaksi.py`

**Fungsi:**
- Membaca file JSON export dari Telegram (`data/raw/result.json`)
- Filter transaksi SUKSES dengan pola pengurangan saldo
- Filter hanya produk digital (pulsa, token PLN, e-wallet, game)
- Output ke Excel dengan format terstruktur

**Cara menjalankan:**
```bash
python ekstraksi_transaksi.py
```

**Output:**
- `data/processed/transaksi_final.xlsx`

**Kolom hasil:**
| Kolom | Deskripsi |
|-------|-----------|
| Tanggal | Tanggal transaksi (YYYY-MM-DD) |
| Waktu | Waktu transaksi (HH:MM:SS) |
| Hari | Nama hari (Senin-Minggu) |
| Kategori_Produk | Kategori (E-Wallet Dana, Token PLN, dll) |
| Kode_Produk | Kode singkat (DN, PLN, T, dll) |
| Kode_Transaksi | Kode lengkap (DN50, PLN20, dll) |
| Nomor_Transaksi | Nomor tujuan |
| Nomor_Seri | Serial number transaksi |
| Saldo | Saldo awal |
| Harga_Jual | Nominal transaksi |

---

### Langkah 2: Agregasi Time Series

**Script:** `agregasi_time_series.py`

**Fungsi:**
- Menggabungkan semua file transaksi
- Agregasi per hari (termasuk hari tanpa transaksi = 0)
- Menghasilkan 3 jenis agregasi:
  1. Per kode transaksi (DN50, PLN20, dll)
  2. Per kategori produk (E-Wallet, Pulsa, dll)
  3. Total keseluruhan

**Cara menjalankan:**
```bash
python agregasi_time_series.py
```

**Output:**
```
data/final/
├── ts_total.csv                # <- UTAMA untuk LSTM
├── ts_per_kode_long.csv
├── ts_per_kode_jumlah.csv
├── ts_per_kode_nominal.csv
├── ts_per_kategori_long.csv
├── ts_per_kategori_jumlah.csv
├── ts_per_kategori_nominal.csv
└── agregasi_lengkap.xlsx
```

**Format ts_total.csv:**
| Kolom | Deskripsi |
|-------|-----------|
| Tanggal | Tanggal (setiap hari, termasuk yang 0) |
| Jumlah_Transaksi | Total transaksi hari itu |
| Total_Nominal | Total nilai rupiah |
| Hari, Hari_Num, Minggu, Bulan, Tahun | Fitur waktu |
| Is_Weekend | 1 jika Sabtu/Minggu |

---

### Langkah 3: Feature Engineering & Persiapan Data LSTM

**Script:** `prepare_lstm_data.py`

**Fungsi:**
- Membuat fitur dari data time series:
  - **Lag features:** lag_1 sampai lag_30
  - **Rolling features:** mean, std, min, max untuk window 7, 14, 30 hari
  - **Time features:** day_of_week, month, is_weekend + cyclical encoding
  - **Difference features:** diff_1, diff_7, pct_change
  - **Intermittent features:** is_zero, log transform, days_since_last_trx
- Membuat sequences untuk LSTM (60 timesteps)
- Split data: 80% train, 10% validation, 10% test
- Normalisasi dengan MinMaxScaler

**Cara menjalankan:**
```bash
python prepare_lstm_data.py
```

**Output:**
```
models/
├── lstm_data_h1.pkl    # Data untuk horizon 1 hari
├── lstm_data_h7.pkl    # Data untuk horizon 7 hari
└── lstm_data_h30.pkl   # Data untuk horizon 30 hari

data/final/
└── ts_total_features.csv   # Data dengan semua fitur
```

**Konfigurasi (dapat diubah di script):**
```python
SEQUENCE_LENGTH = 60    # Panjang sequence input
HORIZONS = [1, 7, 30]   # Horizon prediksi
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1
```

**Total 42 Fitur yang dihasilkan:**
1. Jumlah_Transaksi (target)
2. Total_Nominal
3. day_of_week, day_of_month, month, week_of_year, is_weekend
4. day_sin, day_cos, month_sin, month_cos, dom_sin, dom_cos (cyclical)
5. lag_1, lag_2, lag_3, lag_7, lag_14, lag_21, lag_30
6. rolling_mean_7, rolling_std_7, rolling_min_7, rolling_max_7
7. rolling_mean_14, rolling_std_14, rolling_min_14, rolling_max_14
8. rolling_mean_30, rolling_std_30, rolling_min_30, rolling_max_30
9. diff_1, diff_7, pct_change
10. is_zero, log, log_rolling_mean_7, log_rolling_std_7
11. log_rolling_mean_30, log_rolling_std_30, days_since_last_trx

---

### Langkah 4: Training Model LSTM

**Script:** `train_lstm.py`

**Fungsi:**
- Training 3 model LSTM untuk horizon berbeda (H-1, H-7, H-30)
- Arsitektur: LSTM(64) -> Dropout -> LSTM(32) -> Dropout -> Dense(16) -> Dense(1)
- Optimizer: AdamW dengan weight decay
- Callbacks: EarlyStopping, ModelCheckpoint, ReduceLROnPlateau

**Cara menjalankan:**
```bash
python train_lstm.py
```

**Output:**
```
models/
├── lstm_model_h1.keras
├── lstm_model_h7.keras
├── lstm_model_h30.keras
├── lstm_model_h*_summary.txt
└── metrics_all_horizons.pkl

reports/
├── 12_multi_horizon_training.png
└── 13_multi_horizon_predictions.png
```

**Konfigurasi (dapat diubah di script):**
```python
LSTM_UNITS_1 = 64
LSTM_UNITS_2 = 32
DROPOUT_RATE = 0.1
LEARNING_RATE = 0.001
EPOCHS = 150
BATCH_SIZE = 32
PATIENCE_EARLY_STOP = 20
PATIENCE_LR_REDUCE = 7
```

**Metrik Evaluasi:**
- RMSE (Root Mean Square Error)
- MAE (Mean Absolute Error)
- MAPE (Mean Absolute Percentage Error)

---

### Langkah 5: Analisis Feature Importance (OPSIONAL)

**Script:** `analyze_feature_importance.py`

**Fungsi:**
- Menganalisis fitur mana yang paling berpengaruh terhadap prediksi
- Menggunakan metode Permutation Importance
- Menjawab pertanyaan sidang: "Dari 42 fitur, mana yang paling penting?"

**Prasyarat:** Langkah 1-4 sudah selesai

**Cara menjalankan:**
```bash
python analyze_feature_importance.py
```

**Output:**
```
reports/
├── 14_feature_importance.png
└── feature_importance_results.csv
```

**Interpretasi:**
- Semakin tinggi nilai importance = semakin penting fitur tersebut
- Fitur dengan importance tinggi: jika diacak, error model naik drastis

---

### Langkah 6: Evaluasi Intermittent Demand (OPSIONAL)

**Script:** `evaluate_intermittent.py`

**Fungsi:**
- Evaluasi performa model terpisah untuk:
  - Hari tanpa transaksi (zero-demand)
  - Hari transaksi rendah (1-5 transaksi)
  - Hari transaksi tinggi (>5 transaksi)
- Penting untuk data dengan banyak hari kosong (101 hari tanpa transaksi)

**Prasyarat:** Langkah 1-4 sudah selesai

**Cara menjalankan:**
```bash
python evaluate_intermittent.py
```

**Output:**
```
reports/
├── 15_intermittent_evaluation.png
└── intermittent_evaluation_results.csv
```

**Metrik yang dihitung per kategori:**
- MAE, RMSE, MAPE, sMAPE
- Akurasi prediksi 0 pada hari zero-demand

---

### Langkah 7: Eksperimen Agregasi Multi-Periode (OPSIONAL)

**Script:** `experiment_aggregation.py`

**Fungsi:**
- Membandingkan performa LSTM dengan agregasi berbeda:
  - Harian (1 hari)
  - 3-Hari
  - Mingguan (7 hari)
- Menjawab: "Apakah agregasi lebih besar meningkatkan akurasi?"

**Prasyarat:** Langkah 1-2 sudah selesai

**Cara menjalankan:**
```bash
python experiment_aggregation.py
```

**Output:**
```
reports/
├── 16_aggregation_experiment.png
└── aggregation_experiment_results.csv
```

---

## Diagram Alur Eksekusi

```
┌─────────────────────────────────────────────────────────────────┐
│                        DATA PREPARATION                          │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│   data/raw/result.json                                          │
│           │                                                      │
│           ▼                                                      │
│   ┌───────────────────────┐                                     │
│   │ 1. ekstraksi_         │                                     │
│   │    transaksi.py       │                                     │
│   └───────────┬───────────┘                                     │
│               │                                                  │
│               ▼                                                  │
│   data/processed/transaksi_final.xlsx                           │
│               │                                                  │
│               ▼                                                  │
│   ┌───────────────────────┐                                     │
│   │ 2. agregasi_          │                                     │
│   │    time_series.py     │                                     │
│   └───────────┬───────────┘                                     │
│               │                                                  │
│               ▼                                                  │
│   data/final/ts_total.csv                                       │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│                     FEATURE ENGINEERING                          │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│   ┌───────────────────────┐                                     │
│   │ 3. prepare_lstm_      │                                     │
│   │    data.py            │                                     │
│   └───────────┬───────────┘                                     │
│               │                                                  │
│               ▼                                                  │
│   models/lstm_data_h1.pkl                                       │
│   models/lstm_data_h7.pkl                                       │
│   models/lstm_data_h30.pkl                                      │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│                      MODEL TRAINING                              │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│   ┌───────────────────────┐                                     │
│   │ 4. train_lstm.py      │                                     │
│   └───────────┬───────────┘                                     │
│               │                                                  │
│               ▼                                                  │
│   models/lstm_model_h1.keras                                    │
│   models/lstm_model_h7.keras                                    │
│   models/lstm_model_h30.keras                                   │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
                            │
                            ▼
┌─────────────────────────────────────────────────────────────────┐
│                    ANALISIS TAMBAHAN                             │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│   ┌───────────────────────┐  ┌───────────────────────┐          │
│   │ 5. analyze_feature_   │  │ 6. evaluate_          │          │
│   │    importance.py      │  │    intermittent.py    │          │
│   └───────────┬───────────┘  └───────────┬───────────┘          │
│               │                          │                       │
│               ▼                          ▼                       │
│   reports/14_feature_      reports/15_intermittent_             │
│           importance.png              evaluation.png            │
│                                                                  │
│   ┌───────────────────────┐                                     │
│   │ 7. experiment_        │                                     │
│   │    aggregation.py     │                                     │
│   └───────────┬───────────┘                                     │
│               │                                                  │
│               ▼                                                  │
│   reports/16_aggregation_experiment.png                         │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## Quick Start (Copy-Paste)

Jalankan semua script secara berurutan:

```bash
# 1. Ekstraksi data transaksi
python ekstraksi_transaksi.py

# 2. Agregasi time series
python agregasi_time_series.py

# 3. Feature engineering
python prepare_lstm_data.py

# 4. Training model
python train_lstm.py

# 5. (Opsional) Feature importance
python analyze_feature_importance.py

# 6. (Opsional) Evaluasi intermittent
python evaluate_intermittent.py

# 7. (Opsional) Eksperimen agregasi
python experiment_aggregation.py
```

---

## Catatan Penting

1. **Urutan Eksekusi WAJIB**: Script 1-4 harus dijalankan berurutan karena ada dependensi data.

2. **Data Input**: Pastikan file `data/raw/result.json` tersedia sebelum menjalankan script pertama.

3. **Waktu Training**: Script `train_lstm.py` membutuhkan waktu cukup lama (10-30 menit tergantung hardware).

4. **GPU**: Jika tersedia GPU, TensorFlow akan otomatis menggunakannya untuk mempercepat training.

5. **Memory**: Untuk dataset besar, pastikan RAM minimal 8GB.

6. **Reproducibility**: Hasil mungkin sedikit berbeda antar run karena random initialization di neural network.

---

## Informasi Dataset

- **Sumber**: Log transaksi Home Server My Fastbiller via Telegram
- **Periode**: ~2 tahun (739 hari)
- **Total Transaksi**: Ribuan transaksi produk digital
- **Produk**: 227 kode transaksi, 20 kategori
- **Top Produk**: PLN20, DN50, DN100, DN20, PLN50
- **Karakteristik**: Intermittent demand (101 hari tanpa transaksi)

---

## Author

Skripsi - Program Studi Informatika

---

## Requirements

Lihat file `requirements.txt` untuk daftar lengkap dependencies.
