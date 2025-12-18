import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
import pickle
import os
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# KONFIGURASI
# ============================================================================

# Get script directory for relative path resolution
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))

# Paths
DATA_DIR = os.path.join(PROJECT_ROOT, 'data', 'final')
OUTPUT_DIR = os.path.join(PROJECT_ROOT, 'data', 'final')
MODEL_DIR = os.path.join(PROJECT_ROOT, 'models')

# LSTM parameters
SEQUENCE_LENGTH = 60  # Gunakan 60 hari untuk memprediksi (diperpanjang dari 30 agar menangkap pola bulanan)

# Multi-horizon support
HORIZONS = [1, 7, 30]  # H-1, H-7, H-30

# Split ratio
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1

# Buat folder jika belum ada
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

# ============================================================================
# FUNGSI FEATURE ENGINEERING
# ============================================================================

def load_data(filepath):
    """Load data time series"""
    print(f"Loading: {filepath}")
    df = pd.read_csv(filepath, parse_dates=['Tanggal'])
    df = df.sort_values('Tanggal').reset_index(drop=True)
    print(f"  Rows: {len(df)}, Columns: {list(df.columns)}")
    return df


def create_lag_features(df, target_col, lags=[1, 2, 3, 7, 14, 21, 30]):
    """Buat lag features"""
    print(f"\nCreating lag features for {target_col}...")
    
    for lag in lags:
        df[f'{target_col}_lag_{lag}'] = df[target_col].shift(lag)
        print(f"  [OK] {target_col}_lag_{lag}")
    
    return df


def create_rolling_features(df, target_col, windows=[7, 14, 30]):
    """Buat rolling mean dan std"""
    print(f"\nCreating rolling features for {target_col}...")
    
    for window in windows:
        df[f'{target_col}_rolling_mean_{window}'] = df[target_col].rolling(window=window).mean()
        df[f'{target_col}_rolling_std_{window}'] = df[target_col].rolling(window=window).std()
        df[f'{target_col}_rolling_min_{window}'] = df[target_col].rolling(window=window).min()
        df[f'{target_col}_rolling_max_{window}'] = df[target_col].rolling(window=window).max()
        print(f"  [OK] Rolling window {window}: mean, std, min, max")
    
    return df


def create_time_features(df, date_col='Tanggal'):
    """Buat fitur waktu termasuk cyclical encoding"""
    print(f"\nCreating time features...")
    
    # Basic time features
    df['day_of_week'] = df[date_col].dt.dayofweek
    df['day_of_month'] = df[date_col].dt.day
    df['month'] = df[date_col].dt.month
    df['week_of_year'] = df[date_col].dt.isocalendar().week.astype(int)
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    
    # Cyclical encoding untuk day of week (lebih baik untuk neural network)
    df['day_sin'] = np.sin(2 * np.pi * df['day_of_week'] / 7)
    df['day_cos'] = np.cos(2 * np.pi * df['day_of_week'] / 7)
    
    # Cyclical encoding untuk month
    df['month_sin'] = np.sin(2 * np.pi * df['month'] / 12)
    df['month_cos'] = np.cos(2 * np.pi * df['month'] / 12)
    
    # Cyclical encoding untuk day of month
    df['dom_sin'] = np.sin(2 * np.pi * df['day_of_month'] / 31)
    df['dom_cos'] = np.cos(2 * np.pi * df['day_of_month'] / 31)
    
    print("  [OK] day_of_week, day_of_month, month, week_of_year, is_weekend")
    print("  [OK] Cyclical: day_sin, day_cos, month_sin, month_cos, dom_sin, dom_cos")
    
    return df


def create_diff_features(df, target_col):
    """Buat difference features untuk stationarity"""
    print(f"\nCreating difference features...")
    
    df[f'{target_col}_diff_1'] = df[target_col].diff(1)
    df[f'{target_col}_diff_7'] = df[target_col].diff(7)
    
    # pct_change bisa menghasilkan inf saat divide by zero
    pct = df[target_col].pct_change()
    pct = pct.replace([np.inf, -np.inf], 0)  # Replace inf dengan 0
    df[f'{target_col}_pct_change'] = pct
    
    print(f"  [OK] diff_1, diff_7, pct_change")
    
    return df


def create_intermittent_features(df, target_col):
    """Buat fitur khusus untuk data intermittent (zero-inflated)"""
    print(f"\nCreating intermittent demand features...")
    
    # 1. Zero indicator (1 jika tidak ada transaksi, 0 jika ada)
    df[f'{target_col}_is_zero'] = (df[target_col] == 0).astype(int)
    
    # 2. Log transform features (menggunakan log1p untuk menangani nilai 0)
    # Log transform membantu menstabilkan varians
    df[f'{target_col}_log'] = np.log1p(df[target_col])
    
    # 3. Rolling stats pada domain logaritma (menangkap tren magnitude eksponensial)
    windows = [7, 30]
    for window in windows:
        df[f'{target_col}_log_rolling_mean_{window}'] = df[f'{target_col}_log'].rolling(window=window).mean()
        df[f'{target_col}_log_rolling_std_{window}'] = df[f'{target_col}_log'].rolling(window=window).std()
    
    # 4. Days since last transaction (jumlah hari sepi berturut-turut)
    days_since_last = []
    counter = 0
    for val in df[target_col].values:
        if val == 0:
            counter += 1
        else:
            counter = 0
        days_since_last.append(counter)
    df[f'{target_col}_days_since_last_trx'] = days_since_last
    
    print(f"  [OK] is_zero indicator")
    print(f"  [OK] log transform (log1p)")
    print(f"  [OK] log rolling stats (mean, std) for windows {windows}")
    print(f"  [OK] days_since_last_trx (consecutive zero days counter)")
    
    return df


def prepare_sequences(data, target_idx, seq_length, forecast_horizon=1):
    """
    Konversi data ke format sequence untuk LSTM
    Input shape: [samples, timesteps, features]
    
    Args:
        data: scaled feature array
        target_idx: index of target column
        seq_length: number of timesteps to look back
        forecast_horizon: how many days ahead to predict
    """
    X, y = [], []
    
    for i in range(len(data) - seq_length - forecast_horizon + 1):
        X.append(data[i:(i + seq_length), :])
        y.append(data[i + seq_length + forecast_horizon - 1, target_idx])
    
    return np.array(X), np.array(y)


def split_data(X, y, train_ratio=0.8, val_ratio=0.1):
    """Split data secara kronologis (time-based split)"""
    n = len(X)
    train_end = int(n * train_ratio)
    val_end = int(n * (train_ratio + val_ratio))
    
    X_train = X[:train_end]
    y_train = y[:train_end]
    
    X_val = X[train_end:val_end]
    y_val = y[train_end:val_end]
    
    X_test = X[val_end:]
    y_test = y[val_end:]
    
    return X_train, y_train, X_val, y_val, X_test, y_test


# ============================================================================
# MAIN FEATURE ENGINEERING
# ============================================================================

def engineer_features_for_target(df, target_col='Jumlah_Transaksi'):
    """Pipeline feature engineering lengkap untuk satu target"""
    
    print(f"\n{'='*70}")
    print(f"FEATURE ENGINEERING: {target_col}")
    print(f"{'='*70}")
    
    # Copy dataframe
    df_feat = df.copy()
    
    # 1. Time features
    df_feat = create_time_features(df_feat)
    
    # 2. Lag features
    df_feat = create_lag_features(df_feat, target_col, lags=[1, 2, 3, 7, 14, 21, 30])
    
    # 3. Rolling features
    df_feat = create_rolling_features(df_feat, target_col, windows=[7, 14, 30])
    
    # 4. Difference features
    df_feat = create_diff_features(df_feat, target_col)

    # 5. Intermittent demand features
    df_feat = create_intermittent_features(df_feat, target_col)
    
    # 5. Drop rows dengan NaN (karena lag dan rolling)
    initial_rows = len(df_feat)
    df_feat = df_feat.dropna()
    print(f"\nDropped NaN rows: {initial_rows} -> {len(df_feat)} ({initial_rows - len(df_feat)} removed)")
    
    return df_feat


def prepare_lstm_data_for_horizon(df_feat, target_col, seq_length, forecast_horizon):
    """Prepare data untuk LSTM training dengan horizon tertentu"""
    
    print(f"\n{'='*70}")
    print(f"PREPARING LSTM DATA - HORIZON H-{forecast_horizon}")
    print(f"{'='*70}")
    
    # Pilih feature columns (exclude date dan target asli)
    exclude_cols = ['Tanggal', 'Hari', 'Hari_Num', 'Minggu', 'Bulan', 'Tahun', 
                    'Tanggal_Bulan', 'Is_Weekend', 'DayOfWeek', 'Month', 'Year', 
                    'YearMonth', 'WeekOfYear', 'DayName']
    
    feature_cols = [col for col in df_feat.columns if col not in exclude_cols]
    
    print(f"\nFeature columns: {len(feature_cols)}")
    
    # Extract features dan target (belum dinormalisasi)
    data = df_feat[feature_cols].values
    target_idx = feature_cols.index(target_col)
    
    print(f"Target column: {target_col} (index: {target_idx})")
    
    # Buat sequence dari data mentah terlebih dahulu
    print(f"Creating sequences (length={seq_length}, horizon={forecast_horizon})...")
    X, y = prepare_sequences(data, target_idx, seq_length, forecast_horizon)
    
    print(f"  X shape (raw): {X.shape}")
    print(f"  y shape (raw): {y.shape}")
    
    # Split data secara kronologis (berbasis sequence)
    print(f"Splitting data ({TRAIN_RATIO*100:.0f}% train, {VAL_RATIO*100:.0f}% val, {TEST_RATIO*100:.0f}% test)...")
    X_train_raw, y_train_raw, X_val_raw, y_val_raw, X_test_raw, y_test_raw = split_data(X, y, TRAIN_RATIO, VAL_RATIO)
    
    print(f"  Train raw: X={X_train_raw.shape}, y={y_train_raw.shape}")
    print(f"  Val raw:   X={X_val_raw.shape}, y={y_val_raw.shape}")
    print(f"  Test raw:  X={X_test_raw.shape}, y={y_test_raw.shape}")
    
    # Normalisasi fitur dengan MinMaxScaler HANYA menggunakan data TRAIN
    n_features = X_train_raw.shape[2]
    scaler = MinMaxScaler(feature_range=(0, 1))
    
    print("Fitting feature scaler on TRAIN set only...")
    X_train_2d = X_train_raw.reshape(-1, n_features)
    scaler.fit(X_train_2d)
    
    def scale_X(X_raw, name):
        X_2d = X_raw.reshape(-1, n_features)
        X_scaled_2d = scaler.transform(X_2d)
        X_scaled = X_scaled_2d.reshape(X_raw.shape)
        print(f"  {name}: {X_scaled.shape}")
        return X_scaled
    
    X_train = scale_X(X_train_raw, "X_train (scaled)")
    X_val = scale_X(X_val_raw, "X_val (scaled)")
    X_test = scale_X(X_test_raw, "X_test (scaled)")
    
    # Normalisasi target (y) HANYA dari data TRAIN
    target_scaler = MinMaxScaler(feature_range=(0, 1))
    print("Fitting target scaler on TRAIN targets only...")
    target_scaler.fit(y_train_raw.reshape(-1, 1))
    
    y_train = target_scaler.transform(y_train_raw.reshape(-1, 1)).flatten()
    y_val = target_scaler.transform(y_val_raw.reshape(-1, 1)).flatten()
    y_test = target_scaler.transform(y_test_raw.reshape(-1, 1)).flatten()
    
    print("Final scaled shapes:")
    print(f"  Train: X={X_train.shape}, y={y_train.shape}")
    print(f"  Val:   X={X_val.shape}, y={y_val.shape}")
    print(f"  Test:  X={X_test.shape}, y={y_test.shape}")
    
    return {
        'X_train': X_train,
        'y_train': y_train,
        'X_val': X_val,
        'y_val': y_val,
        'X_test': X_test,
        'y_test': y_test,
        'scaler': scaler,
        'target_scaler': target_scaler,
        'feature_cols': feature_cols,
        'target_col': target_col,
        'target_idx': target_idx,
        'seq_length': seq_length,
        'forecast_horizon': forecast_horizon,
        'dates': df_feat['Tanggal'].values
    }


def main():
    """Main function untuk feature engineering multi-horizon"""
    
    print()
    print("=" * 70)
    print("FEATURE ENGINEERING UNTUK LSTM - MULTI-HORIZON")
    print("Prediksi Penjualan Produk Digital - My Fastbiller")
    print("=" * 70)
    print(f"Horizons: H-{HORIZONS[0]}, H-{HORIZONS[1]}, H-{HORIZONS[2]}")
    
    # 1. Load data total
    print("\n[1] LOADING DATA...")
    df_total = load_data(f'{DATA_DIR}/ts_total.csv')
    
    # 2. Feature engineering (same for all horizons)
    print("\n[2] FEATURE ENGINEERING...")
    df_feat = engineer_features_for_target(df_total, 'Jumlah_Transaksi')
    
    # Save feature-engineered dataframe
    df_feat.to_csv(f'{OUTPUT_DIR}/ts_total_features.csv', index=False)
    print(f"  [OK] Saved: ts_total_features.csv")
    
    # 3. Prepare LSTM data for each horizon
    print("\n[3] PREPARING LSTM DATA FOR EACH HORIZON...")
    
    all_data = {}
    
    for horizon in HORIZONS:
        lstm_data = prepare_lstm_data_for_horizon(
            df_feat, 
            'Jumlah_Transaksi', 
            SEQUENCE_LENGTH,
            horizon
        )
        
        # Save LSTM-ready data for this horizon
        output_file = f'{MODEL_DIR}/lstm_data_h{horizon}.pkl'
        with open(output_file, 'wb') as f:
            pickle.dump(lstm_data, f)
        print(f"  [OK] Saved: lstm_data_h{horizon}.pkl")
        
        all_data[horizon] = lstm_data
    
    # 4. Summary
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    
    print(f"""
[INFO] DATA PREPARATION COMPLETE - MULTI-HORIZON

Original data: {len(df_total)} rows
After feature engineering: {len(df_feat)} rows
Features: {len(all_data[1]['feature_cols'])}
Sequence length: {SEQUENCE_LENGTH} days

HORIZONS PREPARED:
""")
    
    for horizon in HORIZONS:
        d = all_data[horizon]
        print(f"  H-{horizon}:")
        print(f"    Train samples: {len(d['X_train'])}")
        print(f"    Val samples:   {len(d['X_val'])}")
        print(f"    Test samples:  {len(d['X_test'])}")
        print(f"    Input shape:   {d['X_train'].shape}")
        print()
    
    print("=" * 70)
    print("FEATURE ENGINEERING SELESAI!")
    print("=" * 70)
    
    return all_data


if __name__ == "__main__":
    all_data = main()
