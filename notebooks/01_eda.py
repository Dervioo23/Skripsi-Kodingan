import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
from datetime import datetime
import os
import warnings
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")

# Folder paths
DATA_DIR = 'C:/Kodingan Skripsi2/data/final'
REPORTS_DIR = 'C:/Kodingan Skripsi2/reports'

# Buat folder reports jika belum ada
os.makedirs(REPORTS_DIR, exist_ok=True)

# ============================================================================
# LOAD DATA
# ============================================================================

print("=" * 70)
print("EXPLORATORY DATA ANALYSIS - My Fastbiller")
print("=" * 70)
print()

# Load datasets
print("Loading data...")
df_total = pd.read_csv(f'{DATA_DIR}/ts_total.csv', parse_dates=['Tanggal'])
df_kategori = pd.read_csv(f'{DATA_DIR}/ts_per_kategori_long.csv', parse_dates=['Tanggal'])
df_kode = pd.read_csv(f'{DATA_DIR}/ts_per_kode_long.csv', parse_dates=['Tanggal'])

print(f"  - ts_total.csv: {len(df_total)} hari")
print(f"  - ts_per_kategori_long.csv: {len(df_kategori)} baris")
print(f"  - ts_per_kode_long.csv: {len(df_kode)} baris")

# ============================================================================
# 1. STATISTIK DESKRIPTIF
# ============================================================================

print("\n" + "=" * 70)
print("1. STATISTIK DESKRIPTIF")
print("=" * 70)

print("\n--- Statistik Transaksi Harian ---")
stats = df_total[['Jumlah_Transaksi', 'Total_Nominal']].describe()
print(stats.to_string())

print(f"\n--- Informasi Tambahan ---")
print(f"Periode data: {df_total['Tanggal'].min().date()} s/d {df_total['Tanggal'].max().date()}")
print(f"Total hari: {len(df_total)}")
print(f"Hari tanpa transaksi: {(df_total['Jumlah_Transaksi'] == 0).sum()} ({(df_total['Jumlah_Transaksi'] == 0).mean()*100:.1f}%)")
print(f"Total transaksi: {df_total['Jumlah_Transaksi'].sum():,}")
print(f"Total nominal: Rp {df_total['Total_Nominal'].sum():,.0f}")

# ============================================================================
# 2. VISUALISASI TIME SERIES
# ============================================================================

print("\n" + "=" * 70)
print("2. VISUALISASI TIME SERIES")
print("=" * 70)

fig, axes = plt.subplots(2, 1, figsize=(16, 10))

# Plot jumlah transaksi
ax1 = axes[0]
ax1.plot(df_total['Tanggal'], df_total['Jumlah_Transaksi'], linewidth=0.8, alpha=0.7, color='steelblue')
ax1.fill_between(df_total['Tanggal'], df_total['Jumlah_Transaksi'], alpha=0.3, color='steelblue')

# Moving average 7 hari
ma7 = df_total['Jumlah_Transaksi'].rolling(window=7).mean()
ax1.plot(df_total['Tanggal'], ma7, linewidth=2, color='red', label='MA-7 hari')

ax1.set_title('Jumlah Transaksi Harian', fontsize=14, fontweight='bold')
ax1.set_xlabel('Tanggal')
ax1.set_ylabel('Jumlah Transaksi')
ax1.legend()
ax1.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)

# Plot total nominal
ax2 = axes[1]
ax2.plot(df_total['Tanggal'], df_total['Total_Nominal']/1000000, linewidth=0.8, alpha=0.7, color='green')
ax2.fill_between(df_total['Tanggal'], df_total['Total_Nominal']/1000000, alpha=0.3, color='green')

# Moving average 7 hari
ma7_nominal = df_total['Total_Nominal'].rolling(window=7).mean()
ax2.plot(df_total['Tanggal'], ma7_nominal/1000000, linewidth=2, color='darkred', label='MA-7 hari')

ax2.set_title('Total Nominal Harian (Juta Rupiah)', fontsize=14, fontweight='bold')
ax2.set_xlabel('Tanggal')
ax2.set_ylabel('Nominal (Juta Rp)')
ax2.legend()
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)

plt.tight_layout()
plt.savefig(f'{REPORTS_DIR}/01_time_series_overview.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ Saved: 01_time_series_overview.png")

# ============================================================================
# 3. DISTRIBUSI TRANSAKSI
# ============================================================================

print("\n" + "=" * 70)
print("3. DISTRIBUSI TRANSAKSI")
print("=" * 70)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Histogram jumlah transaksi
ax1 = axes[0]
ax1.hist(df_total['Jumlah_Transaksi'], bins=50, edgecolor='white', alpha=0.7, color='steelblue')
ax1.axvline(df_total['Jumlah_Transaksi'].mean(), color='red', linestyle='--', linewidth=2, label=f'Mean: {df_total["Jumlah_Transaksi"].mean():.1f}')
ax1.axvline(df_total['Jumlah_Transaksi'].median(), color='orange', linestyle='--', linewidth=2, label=f'Median: {df_total["Jumlah_Transaksi"].median():.1f}')
ax1.set_title('Distribusi Jumlah Transaksi Harian', fontsize=12, fontweight='bold')
ax1.set_xlabel('Jumlah Transaksi')
ax1.set_ylabel('Frekuensi')
ax1.legend()

# Histogram nominal
ax2 = axes[1]
ax2.hist(df_total['Total_Nominal']/1000000, bins=50, edgecolor='white', alpha=0.7, color='green')
ax2.axvline(df_total['Total_Nominal'].mean()/1000000, color='red', linestyle='--', linewidth=2, label=f'Mean: {df_total["Total_Nominal"].mean()/1000000:.2f} Jt')
ax2.set_title('Distribusi Total Nominal Harian', fontsize=12, fontweight='bold')
ax2.set_xlabel('Nominal (Juta Rp)')
ax2.set_ylabel('Frekuensi')
ax2.legend()

plt.tight_layout()
plt.savefig(f'{REPORTS_DIR}/02_distribusi_transaksi.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ Saved: 02_distribusi_transaksi.png")

# ============================================================================
# 4. POLA MINGGUAN (DAY OF WEEK)
# ============================================================================

print("\n" + "=" * 70)
print("4. POLA MINGGUAN")
print("=" * 70)

# Tambah kolom hari
df_total['DayOfWeek'] = df_total['Tanggal'].dt.dayofweek
day_names = ['Senin', 'Selasa', 'Rabu', 'Kamis', 'Jumat', 'Sabtu', 'Minggu']

# Agregasi per hari
weekly_pattern = df_total.groupby('DayOfWeek').agg({
    'Jumlah_Transaksi': ['mean', 'std', 'sum'],
    'Total_Nominal': ['mean', 'sum']
}).round(2)

print("\n--- Rata-rata Transaksi per Hari ---")
for i, day in enumerate(day_names):
    mean_trx = df_total[df_total['DayOfWeek'] == i]['Jumlah_Transaksi'].mean()
    print(f"  {day}: {mean_trx:.1f} transaksi")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Bar chart rata-rata transaksi per hari
ax1 = axes[0]
means = [df_total[df_total['DayOfWeek'] == i]['Jumlah_Transaksi'].mean() for i in range(7)]
stds = [df_total[df_total['DayOfWeek'] == i]['Jumlah_Transaksi'].std() for i in range(7)]
bars = ax1.bar(day_names, means, yerr=stds, capsize=5, color='steelblue', alpha=0.7, edgecolor='white')
ax1.axhline(df_total['Jumlah_Transaksi'].mean(), color='red', linestyle='--', label='Rata-rata keseluruhan')
ax1.set_title('Rata-rata Transaksi per Hari', fontsize=12, fontweight='bold')
ax1.set_ylabel('Jumlah Transaksi')
ax1.legend()
ax1.set_xticklabels(day_names, rotation=45)

# Box plot per hari
ax2 = axes[1]
data_per_day = [df_total[df_total['DayOfWeek'] == i]['Jumlah_Transaksi'].values for i in range(7)]
bp = ax2.boxplot(data_per_day, labels=day_names, patch_artist=True)
colors = plt.cm.Blues(np.linspace(0.3, 0.7, 7))
for patch, color in zip(bp['boxes'], colors):
    patch.set_facecolor(color)
ax2.set_title('Distribusi Transaksi per Hari', fontsize=12, fontweight='bold')
ax2.set_ylabel('Jumlah Transaksi')
ax2.set_xticklabels(day_names, rotation=45)

plt.tight_layout()
plt.savefig(f'{REPORTS_DIR}/03_pola_mingguan.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ Saved: 03_pola_mingguan.png")

# ============================================================================
# 5. POLA BULANAN
# ============================================================================

print("\n" + "=" * 70)
print("5. POLA BULANAN")
print("=" * 70)

df_total['Month'] = df_total['Tanggal'].dt.month
df_total['Year'] = df_total['Tanggal'].dt.year
df_total['YearMonth'] = df_total['Tanggal'].dt.to_period('M')

# Agregasi bulanan
monthly = df_total.groupby('YearMonth').agg({
    'Jumlah_Transaksi': 'sum',
    'Total_Nominal': 'sum'
}).reset_index()
monthly['YearMonth'] = monthly['YearMonth'].astype(str)

fig, ax = plt.subplots(figsize=(16, 6))

x = range(len(monthly))
bars = ax.bar(x, monthly['Jumlah_Transaksi'], color='steelblue', alpha=0.7, edgecolor='white')  
ax.set_xticks(x)
ax.set_xticklabels(monthly['YearMonth'], rotation=45, ha='right')
ax.set_title('Total Transaksi per Bulan', fontsize=14, fontweight='bold')
ax.set_xlabel('Bulan')
ax.set_ylabel('Jumlah Transaksi')

# Trend line
z = np.polyfit(range(len(monthly)), monthly['Jumlah_Transaksi'], 1)
p = np.poly1d(z)
ax.plot(x, p(x), 'r--', linewidth=2, label=f'Trend (slope: {z[0]:.1f}/bulan)')
ax.legend()

plt.tight_layout()
plt.savefig(f'{REPORTS_DIR}/04_pola_bulanan.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ Saved: 04_pola_bulanan.png")

# ============================================================================
# 6. TOP KATEGORI PRODUK
# ============================================================================

print("\n" + "=" * 70)
print("6. TOP KATEGORI PRODUK")
print("=" * 70)

# Agregasi per kategori
kategori_stats = df_kategori.groupby('Kategori_Produk').agg({
    'Jumlah_Transaksi': 'sum',
    'Total_Nominal': 'sum'
}).sort_values('Jumlah_Transaksi', ascending=False)

print("\n--- Top 10 Kategori (by Transaksi) ---")
for i, (kat, row) in enumerate(kategori_stats.head(10).iterrows(), 1):
    print(f"  {i}. {kat}: {row['Jumlah_Transaksi']:,} trx, Rp {row['Total_Nominal']:,.0f}")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# Bar chart transaksi
ax1 = axes[0]
top10_kat = kategori_stats.head(10)
colors = plt.cm.Blues(np.linspace(0.3, 0.9, 10))[::-1]
bars = ax1.barh(range(10), top10_kat['Jumlah_Transaksi'], color=colors)
ax1.set_yticks(range(10))
ax1.set_yticklabels(top10_kat.index)
ax1.invert_yaxis()
ax1.set_title('Top 10 Kategori (Jumlah Transaksi)', fontsize=12, fontweight='bold')
ax1.set_xlabel('Jumlah Transaksi')

# Tambah label nilai
for i, v in enumerate(top10_kat['Jumlah_Transaksi']):
    ax1.text(v + 50, i, f'{v:,}', va='center', fontsize=9)

# Pie chart proporsi
ax2 = axes[1]
top5 = kategori_stats.head(5)
others = kategori_stats.iloc[5:]['Jumlah_Transaksi'].sum()
pie_data = list(top5['Jumlah_Transaksi']) + [others]
pie_labels = list(top5.index) + ['Lainnya']
colors_pie = plt.cm.Set3(np.linspace(0, 1, 6))
wedges, texts, autotexts = ax2.pie(pie_data, labels=pie_labels, autopct='%1.1f%%', 
                                    colors=colors_pie, startangle=90)
ax2.set_title('Proporsi Top 5 Kategori', fontsize=12, fontweight='bold')

plt.tight_layout()
plt.savefig(f'{REPORTS_DIR}/05_top_kategori.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ Saved: 05_top_kategori.png")

# ============================================================================
# 7. TOP KODE TRANSAKSI
# ============================================================================

print("\n" + "=" * 70)
print("7. TOP KODE TRANSAKSI")
print("=" * 70)

# Agregasi per kode
kode_stats = df_kode.groupby('Kode_Transaksi').agg({
    'Jumlah_Transaksi': 'sum',
    'Total_Nominal': 'sum'
}).sort_values('Jumlah_Transaksi', ascending=False)

print("\n--- Top 15 Kode Transaksi ---")
for i, (kode, row) in enumerate(kode_stats.head(15).iterrows(), 1):
    print(f"  {i:2}. {kode:8} : {row['Jumlah_Transaksi']:>6,} trx, Rp {row['Total_Nominal']:>12,.0f}")

fig, ax = plt.subplots(figsize=(14, 8))

top15 = kode_stats.head(15)
colors = plt.cm.viridis(np.linspace(0.2, 0.8, 15))[::-1]
bars = ax.barh(range(15), top15['Jumlah_Transaksi'], color=colors)
ax.set_yticks(range(15))
ax.set_yticklabels(top15.index)
ax.invert_yaxis()
ax.set_title('Top 15 Kode Transaksi', fontsize=14, fontweight='bold')
ax.set_xlabel('Jumlah Transaksi')

# Tambah label nilai
for i, v in enumerate(top15['Jumlah_Transaksi']):
    ax.text(v + 30, i, f'{v:,}', va='center', fontsize=9)

plt.tight_layout()
plt.savefig(f'{REPORTS_DIR}/06_top_kode_transaksi.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ Saved: 06_top_kode_transaksi.png")

# ============================================================================
# 8. ANALISIS ZERO-DAYS (HARI TANPA TRANSAKSI)
# ============================================================================

print("\n" + "=" * 70)
print("8. ANALISIS ZERO-DAYS")
print("=" * 70)

zero_days = df_total[df_total['Jumlah_Transaksi'] == 0]
print(f"\nTotal hari tanpa transaksi: {len(zero_days)} dari {len(df_total)} hari ({len(zero_days)/len(df_total)*100:.1f}%)")

if len(zero_days) > 0:
    print("\n--- Distribusi Zero-Days per Hari ---")
    zero_by_day = zero_days['DayOfWeek'].value_counts().sort_index()
    for i in range(7):
        count = zero_by_day.get(i, 0)
        print(f"  {day_names[i]}: {count} hari")

# ============================================================================
# 9. AUTOCORRELATION
# ============================================================================

print("\n" + "=" * 70)
print("9. AUTOCORRELATION ANALYSIS")
print("=" * 70)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# ACF manual
lags = range(1, 31)
acf_values = [df_total['Jumlah_Transaksi'].autocorr(lag=l) for l in lags]

ax1 = axes[0]
ax1.bar(lags, acf_values, color='steelblue', alpha=0.7)
ax1.axhline(0, color='black', linewidth=0.5)
ax1.axhline(1.96/np.sqrt(len(df_total)), color='red', linestyle='--', alpha=0.5)
ax1.axhline(-1.96/np.sqrt(len(df_total)), color='red', linestyle='--', alpha=0.5)
ax1.set_title('Autocorrelation (Lag 1-30)', fontsize=12, fontweight='bold')
ax1.set_xlabel('Lag (hari)')
ax1.set_ylabel('Autocorrelation')

# Highlight lag 7 (weekly)
ax1.bar([7], [acf_values[6]], color='red', alpha=0.8, label=f'Lag-7: {acf_values[6]:.3f}')
ax1.legend()

# Scatter plot lag-1
ax2 = axes[1]
ax2.scatter(df_total['Jumlah_Transaksi'].iloc[:-1], 
            df_total['Jumlah_Transaksi'].iloc[1:], 
            alpha=0.3, s=10)
ax2.set_title(f'Lag-1 Scatter Plot (r={df_total["Jumlah_Transaksi"].autocorr(lag=1):.3f})', fontsize=12, fontweight='bold')
ax2.set_xlabel('Transaksi Hari ke-t')
ax2.set_ylabel('Transaksi Hari ke-(t+1)')

# Trend line
z = np.polyfit(df_total['Jumlah_Transaksi'].iloc[:-1], df_total['Jumlah_Transaksi'].iloc[1:], 1)
p = np.poly1d(z)
x_line = np.linspace(df_total['Jumlah_Transaksi'].min(), df_total['Jumlah_Transaksi'].max(), 100)
ax2.plot(x_line, p(x_line), 'r--', linewidth=2)

plt.tight_layout()
plt.savefig(f'{REPORTS_DIR}/07_autocorrelation.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ Saved: 07_autocorrelation.png")

print(f"\nAutocorrelation signifikan:")
print(f"  - Lag-1 (kemarin): {acf_values[0]:.3f}")
print(f"  - Lag-7 (minggu lalu): {acf_values[6]:.3f}")

# ============================================================================
# 10. HEATMAP KALENDER
# ============================================================================

print("\n" + "=" * 70)
print("10. HEATMAP KALENDER")
print("=" * 70)

# Pivot untuk heatmap
df_total['WeekOfYear'] = df_total['Tanggal'].dt.isocalendar().week
df_total['DayName'] = df_total['Tanggal'].dt.day_name()

# Ambil data tahun terakhir saja untuk visualisasi
last_year = df_total[df_total['Year'] == df_total['Year'].max()]

fig, ax = plt.subplots(figsize=(16, 8))

# Heatmap per bulan dan hari
pivot = df_total.pivot_table(
    index='DayOfWeek', 
    columns='Month', 
    values='Jumlah_Transaksi', 
    aggfunc='mean'
)
pivot.index = [day_names[i] for i in pivot.index]
month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'Mei', 'Jun', 'Jul', 'Agu', 'Sep', 'Okt', 'Nov', 'Des']
pivot.columns = [month_names[i-1] for i in pivot.columns]

sns.heatmap(pivot, annot=True, fmt='.1f', cmap='YlOrRd', ax=ax, 
            linewidths=0.5, cbar_kws={'label': 'Rata-rata Transaksi'})
ax.set_title('Heatmap Rata-rata Transaksi (Hari vs Bulan)', fontsize=14, fontweight='bold')
ax.set_xlabel('Bulan')
ax.set_ylabel('Hari')

plt.tight_layout()
plt.savefig(f'{REPORTS_DIR}/08_heatmap_kalender.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ Saved: 08_heatmap_kalender.png")

# ============================================================================
# 11. TREND PER KATEGORI UTAMA
# ============================================================================

print("\n" + "=" * 70)
print("11. TREND PER KATEGORI UTAMA")
print("=" * 70)

# Top 5 kategori
top5_kat = kategori_stats.head(5).index.tolist()

fig, axes = plt.subplots(3, 2, figsize=(16, 12))
axes = axes.flatten()

for i, kat in enumerate(top5_kat):
    ax = axes[i]
    data = df_kategori[df_kategori['Kategori_Produk'] == kat].sort_values('Tanggal')
    
    # Agregasi bulanan
    data['YearMonth'] = data['Tanggal'].dt.to_period('M')
    monthly = data.groupby('YearMonth')['Jumlah_Transaksi'].sum().reset_index()
    monthly['YearMonth'] = monthly['YearMonth'].astype(str)
    
    ax.plot(range(len(monthly)), monthly['Jumlah_Transaksi'], marker='o', markersize=4, linewidth=1.5)
    ax.fill_between(range(len(monthly)), monthly['Jumlah_Transaksi'], alpha=0.3)
    ax.set_title(f'{kat}', fontsize=11, fontweight='bold')
    ax.set_xlabel('Bulan')
    ax.set_ylabel('Transaksi')
    
    # Set x ticks
    tick_positions = range(0, len(monthly), max(1, len(monthly)//6))
    ax.set_xticks(tick_positions)
    ax.set_xticklabels([monthly['YearMonth'].iloc[p] for p in tick_positions], rotation=45, fontsize=8)

# Hapus subplot kosong
axes[5].axis('off')

plt.suptitle('Trend Bulanan per Kategori Utama', fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(f'{REPORTS_DIR}/09_trend_per_kategori.png', dpi=150, bbox_inches='tight')
plt.close()
print("  ✓ Saved: 09_trend_per_kategori.png")

# ============================================================================
# SUMMARY
# ============================================================================

print("\n" + "=" * 70)
print("SUMMARY EDA")
print("=" * 70)

print(f"""
📊 RINGKASAN ANALISIS:

1. PERIODE DATA
   - Rentang: {df_total['Tanggal'].min().date()} s/d {df_total['Tanggal'].max().date()}
   - Total: {len(df_total)} hari (~{len(df_total)//30} bulan)

2. VOLUME TRANSAKSI
   - Total transaksi: {df_total['Jumlah_Transaksi'].sum():,}
   - Total nominal: Rp {df_total['Total_Nominal'].sum():,.0f}
   - Rata-rata/hari: {df_total['Jumlah_Transaksi'].mean():.1f} transaksi

3. KARAKTERISTIK DATA
   - Hari tanpa transaksi: {(df_total['Jumlah_Transaksi'] == 0).sum()} ({(df_total['Jumlah_Transaksi'] == 0).mean()*100:.1f}%)
   - Data bersifat INTERMITTENT (banyak zero-days)
   - Autocorrelation Lag-7: {acf_values[6]:.3f} (pola mingguan)

4. TOP PRODUK
   - Kategori: {', '.join(kategori_stats.head(3).index.tolist())}
   - Kode: {', '.join(kode_stats.head(5).index.tolist())}

5. IMPLIKASI UNTUK LSTM
   - Perlu handle zero-inflated data
   - Gunakan lag features (t-1, t-7)
   - Pertimbangkan day-of-week encoding

📁 Visualisasi tersimpan di: {os.path.abspath(REPORTS_DIR)}/
""")

print("=" * 70)
print("EDA SELESAI!")
print("=" * 70)
