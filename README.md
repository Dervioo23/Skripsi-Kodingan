# Prediksi Penjualan Produk Digital - My Fastbiller
## Menggunakan Long Short-Term Memory (LSTM)

Proyek skripsi untuk memprediksi penjualan produk digital (pulsa, token PLN, e-wallet, top-up game) menggunakan model LSTM multi-horizon (H-1, H-7, H-30).

## Struktur Folder
```text
.
├── Analisis Tambahan/          # Script analisis pendukung Bab IV
│   ├── analyze_feature_importance.py
│   ├── evaluate_intermittent.py
│   └── experiment_aggregation.py
├── data/
│   ├── final/                  # Dataset siap training (.csv)
│   ├── processed/              # Data hasil ekstraksi (.xlsx)
│   └── raw/                    # Source JSON dari Telegram (result.json)
├── Log/                        # Ringkasan model & hasil analisis (.txt)
├── models/                     # File model terlatih (.keras) & data pkl
├── reports/                    # Grafik & laporan evaluasi (.png, .csv)
├── README.md                   # Dokumentasi proyek
├── agregasi_time_series.py     # Script tahap 2
├── ekstraksi_transaksi.py      # Script tahap 1
├── prepare_lstm_data.py        # Script tahap 3
├── requirements.txt            # Daftar library Python
└── train_lstm.py               # Script tahap 4 (Final)
```

## Urutan Eksekusi Script (Pipeline Utama)
Untuk hasil terbaik, jalankan script sesuai urutan berikut:

1.  **`ekstraksi_transaksi.py`**: Mengekstrak pesan dari `result.json` menjadi data transaksi bersih.
2.  **`agregasi_time_series.py`**: Mengubah data transaksi menjadi format time series harian.
3.  **`prepare_lstm_data.py`**: Melakukan feature engineering (lag, rolling, cyclical) dan menyiapkan sequence LSTM.
4.  **`train_lstm.py`**: Melakukan training model LSTM untuk horizon H-1, H-7, dan H-30. 
    *   *Output: Model disimpan di `models/`, Ringkasan arsitektur di `Log/`.*

---

## Analisis Tambahan (Untuk Pembahasan Skripsi)
Setelah pipeline utama selesai, Anda dapat menjalankan script di folder `Analisis Tambahan/` untuk memperkuat pembahasan di Bab IV:

*   **Feature Importance**: `python "Analisis Tambahan/analyze_feature_importance.py"`
    *   Menganalisis fitur apa yang paling berpengaruh terhadap prediksi.
*   **Intermittent Demand**: `python "Analisis Tambahan/evaluate_intermittent.py"`
    *   Mengevaluasi performa model pada hari-hari sepi (zero-demand) vs hari ramai.
*   **Aggregation Experiment**: `python "Analisis Tambahan/experiment_aggregation.py"`
    *   Eksperimen membandingkan prediksi harian, 3-harian, dan mingguan.

---
**Catatan**: Semua log teks dan ringkasan otomatis akan tersimpan di folder `Log/` untuk memudahkan penyusunan lampiran skripsi.
