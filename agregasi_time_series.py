import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

# ============================================================================
# KONFIGURASI
# ============================================================================

# File input (output dari ekstraksi_transaksi.py) - relative to project root
INPUT_FILES = [
    'C:/Kodingan Skripsi2/data/processed/transaksi_final.xlsx',
    'C:/Kodingan Skripsi2/data/processed/transaksi_final2.xlsx'
]

# Folder output
OUTPUT_DIR = 'C:/Kodingan Skripsi2/data/final'

# Mapping kategori produk (sama dengan ekstraksi_transaksi.py)
KATEGORI_PRODUK = {
    'DN': 'E-Wallet Dana',
    'PLN': 'Token PLN',
    'T': 'Pulsa Telkomsel',
    'TT': 'Pulsa Telkomsel',
    'CPH': 'Top Up Game Higgs Domino',
    'MAX': 'E-Wallet Maxim',
    'AX': 'Pulsa Axis',
    'GJC': 'E-Wallet GoPay Customer',
    'TELP': 'Paket Nelpon',
    'TR': 'Pulsa Tri',
    'I': 'Pulsa Indosat',
    'FF': 'Top Up Game Free Fire',
    'SHP': 'E-Wallet ShopeePay',
    'OVO': 'E-Wallet OVO',
    'X': 'Pulsa XL',
    'GJD': 'E-Wallet GoPay Driver',
    'GHD': 'Top Up Game Higgs Domino Koin',
    'SF': 'Pulsa Smartfren',
    'ML': 'Top Up Game Mobile Legends',
    'LA': 'E-Wallet LinkAja',
    'FFM': 'Top Up Game Free Fire Member'
}

# ============================================================================
# FUNGSI UTILITAS
# ============================================================================

def load_and_combine_data(input_files):
    """Load dan gabungkan semua file Excel input"""
    print("=" * 60)
    print("LOAD DATA")
    print("=" * 60)
    
    all_data = []
    
    for file in input_files:
        if os.path.exists(file):
            print(f"  Loading: {file}")
            df = pd.read_excel(file)
            print(f"    - Rows: {len(df):,}")
            all_data.append(df)
        else:
            print(f"  [SKIP] File tidak ditemukan: {file}")
    
    if not all_data:
        raise FileNotFoundError("Tidak ada file input yang ditemukan!")
    
    # Gabungkan semua data
    combined = pd.concat(all_data, ignore_index=True)
    
    # Konversi kolom Tanggal ke datetime
    combined['Tanggal'] = pd.to_datetime(combined['Tanggal'])
    
    # Hapus duplikat jika ada
    before_dedup = len(combined)
    combined = combined.drop_duplicates()
    after_dedup = len(combined)
    
    if before_dedup != after_dedup:
        print(f"\n  Duplikat dihapus: {before_dedup - after_dedup:,}")
    
    print(f"\n  Total data gabungan: {len(combined):,} transaksi")
    print(f"  Rentang tanggal: {combined['Tanggal'].min().date()} s/d {combined['Tanggal'].max().date()}")
    
    return combined


def fill_missing_dates(df, date_col='Tanggal', fill_value=0):
    """Isi tanggal yang tidak ada transaksi dengan nilai 0"""
    date_range = pd.date_range(
        start=df[date_col].min(),
        end=df[date_col].max(),
        freq='D'
    )
    
    # Reindex untuk mengisi tanggal kosong
    df = df.set_index(date_col)
    df = df.reindex(date_range, fill_value=fill_value)
    df.index.name = date_col
    df = df.reset_index()
    
    return df


def add_time_features(df, date_col='Tanggal'):
    """Tambahkan fitur waktu untuk analisis"""
    df = df.copy()
    df['Hari'] = df[date_col].dt.day_name()
    df['Hari_Num'] = df[date_col].dt.dayofweek  # 0=Senin, 6=Minggu
    df['Minggu'] = df[date_col].dt.isocalendar().week
    df['Bulan'] = df[date_col].dt.month
    df['Tahun'] = df[date_col].dt.year
    df['Tanggal_Bulan'] = df[date_col].dt.day
    df['Is_Weekend'] = df['Hari_Num'].isin([5, 6]).astype(int)
    
    return df


# ============================================================================
# FUNGSI AGREGASI
# ============================================================================

def aggregate_per_kode_transaksi(df):
    """
    Agregasi per kode transaksi (DN50, PLN20, dll)
    Format: tanggal | kode_transaksi | jumlah_trx | total_nominal
    """
    print("\n" + "=" * 60)
    print("AGREGASI PER KODE TRANSAKSI")
    print("=" * 60)
    
    # Agregasi per tanggal dan kode transaksi
    agg = df.groupby(['Tanggal', 'Kode_Transaksi']).agg({
        'Harga_Jual': ['count', 'sum']
    }).reset_index()
    
    # Flatten column names
    agg.columns = ['Tanggal', 'Kode_Transaksi', 'Jumlah_Transaksi', 'Total_Nominal']
    
    # Pivot untuk mendapatkan setiap kode sebagai kolom terpisah
    # Format wide untuk analisis per kode
    pivot_jumlah = agg.pivot_table(
        index='Tanggal',
        columns='Kode_Transaksi',
        values='Jumlah_Transaksi',
        fill_value=0
    ).reset_index()
    
    pivot_nominal = agg.pivot_table(
        index='Tanggal',
        columns='Kode_Transaksi',
        values='Total_Nominal',
        fill_value=0
    ).reset_index()
    
    # Fill missing dates
    date_range = pd.date_range(
        start=df['Tanggal'].min(),
        end=df['Tanggal'].max(),
        freq='D'
    )
    
    pivot_jumlah = pivot_jumlah.set_index('Tanggal').reindex(date_range, fill_value=0).reset_index()
    pivot_jumlah = pivot_jumlah.rename(columns={'index': 'Tanggal'})
    
    pivot_nominal = pivot_nominal.set_index('Tanggal').reindex(date_range, fill_value=0).reset_index()
    pivot_nominal = pivot_nominal.rename(columns={'index': 'Tanggal'})
    
    # Statistik
    unique_kode = agg['Kode_Transaksi'].nunique()
    print(f"  Jumlah kode transaksi unik: {unique_kode}")
    print(f"  Total baris (long format): {len(agg):,}")
    print(f"  Total baris (wide format): {len(pivot_jumlah):,}")
    
    # Top 10 kode transaksi
    top_kode = agg.groupby('Kode_Transaksi')['Jumlah_Transaksi'].sum().nlargest(10)
    print("\n  Top 10 Kode Transaksi:")
    for kode, count in top_kode.items():
        print(f"    - {kode}: {count:,} transaksi")
    
    return {
        'long': agg,  # Format long untuk analisis
        'wide_jumlah': pivot_jumlah,  # Format wide untuk LSTM (jumlah transaksi)
        'wide_nominal': pivot_nominal  # Format wide untuk LSTM (nominal)
    }


def aggregate_per_kategori(df):
    """
    Agregasi per kategori produk (E-Wallet Dana, Token PLN, dll)
    Format: tanggal | kategori | jumlah_trx | total_nominal
    """
    print("\n" + "=" * 60)
    print("AGREGASI PER KATEGORI PRODUK")
    print("=" * 60)
    
    # Agregasi per tanggal dan kategori
    agg = df.groupby(['Tanggal', 'Kategori_Produk']).agg({
        'Harga_Jual': ['count', 'sum']
    }).reset_index()
    
    # Flatten column names
    agg.columns = ['Tanggal', 'Kategori_Produk', 'Jumlah_Transaksi', 'Total_Nominal']
    
    # Pivot untuk format wide
    pivot_jumlah = agg.pivot_table(
        index='Tanggal',
        columns='Kategori_Produk',
        values='Jumlah_Transaksi',
        fill_value=0
    ).reset_index()
    
    pivot_nominal = agg.pivot_table(
        index='Tanggal',
        columns='Kategori_Produk',
        values='Total_Nominal',
        fill_value=0
    ).reset_index()
    
    # Fill missing dates
    date_range = pd.date_range(
        start=df['Tanggal'].min(),
        end=df['Tanggal'].max(),
        freq='D'
    )
    
    pivot_jumlah = pivot_jumlah.set_index('Tanggal').reindex(date_range, fill_value=0).reset_index()
    pivot_jumlah = pivot_jumlah.rename(columns={'index': 'Tanggal'})
    
    pivot_nominal = pivot_nominal.set_index('Tanggal').reindex(date_range, fill_value=0).reset_index()
    pivot_nominal = pivot_nominal.rename(columns={'index': 'Tanggal'})
    
    # Statistik
    unique_kategori = agg['Kategori_Produk'].nunique()
    print(f"  Jumlah kategori unik: {unique_kategori}")
    print(f"  Total baris (long format): {len(agg):,}")
    print(f"  Total baris (wide format): {len(pivot_jumlah):,}")
    
    # Breakdown per kategori
    kategori_stats = agg.groupby('Kategori_Produk').agg({
        'Jumlah_Transaksi': 'sum',
        'Total_Nominal': 'sum'
    }).sort_values('Jumlah_Transaksi', ascending=False)
    
    print("\n  Breakdown per Kategori:")
    for kat, row in kategori_stats.iterrows():
        print(f"    - {kat}: {row['Jumlah_Transaksi']:,} trx, Rp {row['Total_Nominal']:,.0f}")
    
    return {
        'long': agg,
        'wide_jumlah': pivot_jumlah,
        'wide_nominal': pivot_nominal
    }


def aggregate_total(df):
    """
    Agregasi total keseluruhan
    Format: tanggal | jumlah_trx | total_nominal
    """
    print("\n" + "=" * 60)
    print("AGREGASI TOTAL KESELURUHAN")
    print("=" * 60)
    
    # Agregasi per tanggal
    agg = df.groupby('Tanggal').agg({
        'Harga_Jual': ['count', 'sum']
    }).reset_index()
    
    # Flatten column names
    agg.columns = ['Tanggal', 'Jumlah_Transaksi', 'Total_Nominal']
    
    # Fill missing dates
    agg = fill_missing_dates(agg, date_col='Tanggal', fill_value=0)
    
    # Tambah fitur waktu
    agg = add_time_features(agg)
    
    # Statistik
    print(f"  Total baris: {len(agg):,} hari")
    print(f"  Rentang: {agg['Tanggal'].min().date()} s/d {agg['Tanggal'].max().date()}")
    print(f"\n  Statistik Jumlah Transaksi Harian:")
    print(f"    - Mean: {agg['Jumlah_Transaksi'].mean():.2f}")
    print(f"    - Std: {agg['Jumlah_Transaksi'].std():.2f}")
    print(f"    - Min: {agg['Jumlah_Transaksi'].min()}")
    print(f"    - Max: {agg['Jumlah_Transaksi'].max()}")
    print(f"    - Hari tanpa transaksi (0): {(agg['Jumlah_Transaksi'] == 0).sum()}")
    
    print(f"\n  Statistik Total Nominal Harian:")
    print(f"    - Mean: Rp {agg['Total_Nominal'].mean():,.0f}")
    print(f"    - Total: Rp {agg['Total_Nominal'].sum():,.0f}")
    
    return agg


# ============================================================================
# FUNGSI SAVE
# ============================================================================

def save_outputs(agg_kode, agg_kategori, agg_total, output_dir):
    """Simpan semua hasil agregasi ke file CSV"""
    print("\n" + "=" * 60)
    print("MENYIMPAN OUTPUT")
    print("=" * 60)
    
    # Buat folder output jika belum ada
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Per Kode Transaksi
    agg_kode['long'].to_csv(f'{output_dir}/ts_per_kode_long.csv', index=False)
    agg_kode['wide_jumlah'].to_csv(f'{output_dir}/ts_per_kode_jumlah.csv', index=False)
    agg_kode['wide_nominal'].to_csv(f'{output_dir}/ts_per_kode_nominal.csv', index=False)
    print(f"  ✓ ts_per_kode_long.csv")
    print(f"  ✓ ts_per_kode_jumlah.csv")
    print(f"  ✓ ts_per_kode_nominal.csv")
    
    # 2. Per Kategori
    agg_kategori['long'].to_csv(f'{output_dir}/ts_per_kategori_long.csv', index=False)
    agg_kategori['wide_jumlah'].to_csv(f'{output_dir}/ts_per_kategori_jumlah.csv', index=False)
    agg_kategori['wide_nominal'].to_csv(f'{output_dir}/ts_per_kategori_nominal.csv', index=False)
    print(f"  ✓ ts_per_kategori_long.csv")
    print(f"  ✓ ts_per_kategori_jumlah.csv")
    print(f"  ✓ ts_per_kategori_nominal.csv")
    
    # 3. Total
    agg_total.to_csv(f'{output_dir}/ts_total.csv', index=False)
    print(f"  ✓ ts_total.csv")
    
    # Simpan juga ke Excel untuk review manual
    with pd.ExcelWriter(f'{output_dir}/agregasi_lengkap.xlsx', engine='openpyxl') as writer:
        agg_kode['long'].to_excel(writer, sheet_name='Per_Kode_Long', index=False)
        agg_kategori['long'].to_excel(writer, sheet_name='Per_Kategori_Long', index=False)
        agg_total.to_excel(writer, sheet_name='Total_Harian', index=False)
    print(f"  ✓ agregasi_lengkap.xlsx (Excel untuk review)")
    
    print(f"\n  Output folder: {os.path.abspath(output_dir)}")


# ============================================================================
# MAIN
# ============================================================================

def main():
    print()
    print("=" * 60)
    print("AGREGASI TIME SERIES UNTUK LSTM")
    print("Prediksi Penjualan Produk Digital - My Fastbiller")
    print("=" * 60)
    print()
    
    # 1. Load dan gabungkan data
    df = load_and_combine_data(INPUT_FILES)
    
    # 2. Agregasi per kode transaksi
    agg_kode = aggregate_per_kode_transaksi(df)
    
    # 3. Agregasi per kategori
    agg_kategori = aggregate_per_kategori(df)
    
    # 4. Agregasi total
    agg_total = aggregate_total(df)
    
    # 5. Simpan output
    save_outputs(agg_kode, agg_kategori, agg_total, OUTPUT_DIR)
    
    print("\n" + "=" * 60)
    print("SELESAI!")
    print("=" * 60)
    print(f"\nData time series siap untuk pemodelan LSTM.")
    print(f"Gunakan file CSV di folder '{OUTPUT_DIR}/' untuk training.")


if __name__ == "__main__":
    main()
