# 🏪 Prediksi Penjualan Produk Digital - My Fastbiller

Aplikasi prediksi penjualan produk digital menggunakan **Long Short-Term Memory (LSTM)** untuk Konter My Fastbiller.

## 📁 Struktur Folder

```
c:\Kodingan Skripsi2\
├── data/
│   ├── raw/                    # Data mentah (JSON dari Telegram)
│   ├── processed/              # Data hasil preprocessing (Excel)
│   └── final/                  # Dataset time series siap modeling (CSV)
├── notebooks/                  # Jupyter notebooks untuk EDA & eksperimen
├── src/
│   ├── data_preparation/       # Script preprocessing & agregasi
│   ├── feature_engineering/    # Script feature engineering
│   ├── models/                 # Script training model LSTM
│   └── evaluation/             # Script evaluasi model
├── dashboard/                  # Flask web application
│   ├── templates/              # HTML templates
│   ├── static/                 # CSS, JS, images
│   └── app.py                  # Main Flask app
├── models/                     # Saved models (.h5, .keras)
├── reports/                    # Hasil analisis & visualisasi
└── requirements.txt            # Dependencies
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Data Preparation

```bash
cd src/data_preparation
python ekstraksi_transaksi.py    # Ekstrak data dari JSON
python agregasi_time_series.py   # Buat time series
```

### 3. Run Dashboard (coming soon)

```bash
cd dashboard
python app.py
```

## 📊 Dataset

- **Sumber**: Log transaksi Home Server My Fastbiller via Telegram
- **Periode**: ~2 tahun (739 hari)
- **Produk**: 227 kode transaksi, 20 kategori
- **Top Produk**: PLN20, DN50, DN100, DN20, PLN50

## 🔬 Metodologi

- **Framework**: CRISP-DM
- **Model**: LSTM (Long Short-Term Memory)
- **Evaluasi**: RMSE, MAPE
- **Dashboard**: Flask + Chart.js

## 👤 Author

Skripsi - Informatika
