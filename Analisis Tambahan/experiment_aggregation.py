import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from keras.models import Sequential
from keras.layers import LSTM, Dense, Dropout
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
from keras.optimizers import AdamW
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# KONFIGURASI
# ============================================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(PROJECT_ROOT, 'data', 'final')
REPORT_DIR = os.path.join(PROJECT_ROOT, 'reports')
LOG_DIR = os.path.join(PROJECT_ROOT, 'Log')

os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# Agregasi periods untuk eksperimen
AGGREGATION_PERIODS = {
    'daily': 1,
    '3_day': 3,
    'weekly': 7
}

# LSTM parameters
SEQUENCE_LENGTH = 30
EPOCHS = 100
BATCH_SIZE = 16
PATIENCE_EARLY = 15
PATIENCE_LR = 5

# ============================================================================
# FUNGSI AGREGASI
# ============================================================================

def load_raw_data():
    """Load data time series harian"""
    filepath = os.path.join(DATA_DIR, 'ts_total.csv')
    print(f"Loading: {filepath}")
    df = pd.read_csv(filepath, parse_dates=['Tanggal'])
    df = df.sort_values('Tanggal').reset_index(drop=True)
    print(f"  Rows: {len(df)}")
    return df


def aggregate_data(df, period_days, period_name):
    """Agregasi data ke periode tertentu"""
    print(f"\n  Aggregating to {period_name} (every {period_days} days)...")
    
    df = df.copy()
    df['Tanggal'] = pd.to_datetime(df['Tanggal'])
    
    if period_days == 1:
        return df
    
    # Buat group berdasarkan periode
    df['period_group'] = (df.index // period_days)
    
    agg = df.groupby('period_group').agg({
        'Tanggal': 'first',
        'Jumlah_Transaksi': 'sum',
        'Total_Nominal': 'sum'
    }).reset_index(drop=True)
    
    print(f"    Original: {len(df)} rows -> Aggregated: {len(agg)} rows")
    print(f"    Mean transaksi per period: {agg['Jumlah_Transaksi'].mean():.2f}")
    print(f"    Zero periods: {(agg['Jumlah_Transaksi'] == 0).sum()}")
    
    return agg


# ============================================================================
# FUNGSI FEATURE ENGINEERING (SIMPLIFIED)
# ============================================================================

def create_features(df, target_col='Jumlah_Transaksi'):
    """Buat fitur sederhana untuk eksperimen"""
    df = df.copy()
    
    # Lag features
    for lag in [1, 2, 3, 7]:
        if lag < len(df):
            df[f'lag_{lag}'] = df[target_col].shift(lag)
    
    # Rolling features
    for window in [3, 7]:
        if window < len(df):
            df[f'rolling_mean_{window}'] = df[target_col].rolling(window=window).mean()
            df[f'rolling_std_{window}'] = df[target_col].rolling(window=window).std()
    
    # Time features
    df['day_of_week'] = df['Tanggal'].dt.dayofweek
    df['month'] = df['Tanggal'].dt.month
    df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
    
    # Drop NaN
    df = df.dropna()
    
    return df


def prepare_sequences(data, target_idx, seq_length):
    """Konversi ke format sequence untuk LSTM"""
    X, y = [], []
    for i in range(len(data) - seq_length):
        X.append(data[i:(i + seq_length), :])
        y.append(data[i + seq_length, target_idx])
    return np.array(X), np.array(y)


def prepare_lstm_data(df, target_col='Jumlah_Transaksi', seq_length=30):
    """Siapkan data untuk LSTM"""
    exclude_cols = ['Tanggal', 'Hari', 'Hari_Num', 'Minggu', 'Bulan', 'Tahun', 
                    'Tanggal_Bulan', 'Is_Weekend']
    
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    if target_col not in feature_cols:
        print(f"    Warning: {target_col} not in feature columns")
        return None
    
    data = df[feature_cols].values
    target_idx = feature_cols.index(target_col)
    
    # Adjust sequence length if needed
    actual_seq_length = min(seq_length, len(data) - 10)
    if actual_seq_length < 5:
        print(f"    Not enough data for sequences (need at least 15 rows)")
        return None
    
    X, y = prepare_sequences(data, target_idx, actual_seq_length)
    
    if len(X) < 20:
        print(f"    Not enough sequences ({len(X)} < 20)")
        return None
    
    # Split
    train_size = int(len(X) * 0.7)
    val_size = int(len(X) * 0.15)
    
    X_train, y_train = X[:train_size], y[:train_size]
    X_val, y_val = X[train_size:train_size+val_size], y[train_size:train_size+val_size]
    X_test, y_test = X[train_size+val_size:], y[train_size+val_size:]
    
    # Scale
    n_features = X_train.shape[2]
    scaler = MinMaxScaler()
    
    X_train_2d = X_train.reshape(-1, n_features)
    scaler.fit(X_train_2d)
    
    X_train = scaler.transform(X_train.reshape(-1, n_features)).reshape(X_train.shape)
    X_val = scaler.transform(X_val.reshape(-1, n_features)).reshape(X_val.shape)
    X_test = scaler.transform(X_test.reshape(-1, n_features)).reshape(X_test.shape)
    
    target_scaler = MinMaxScaler()
    target_scaler.fit(y_train.reshape(-1, 1))
    
    y_train_scaled = target_scaler.transform(y_train.reshape(-1, 1)).flatten()
    y_val_scaled = target_scaler.transform(y_val.reshape(-1, 1)).flatten()
    y_test_scaled = target_scaler.transform(y_test.reshape(-1, 1)).flatten()
    
    return {
        'X_train': X_train, 'y_train': y_train_scaled,
        'X_val': X_val, 'y_val': y_val_scaled,
        'X_test': X_test, 'y_test': y_test_scaled,
        'y_test_raw': y_test,
        'target_scaler': target_scaler,
        'seq_length': actual_seq_length
    }


# ============================================================================
# FUNGSI MODEL
# ============================================================================

def build_lstm_model(input_shape):
    """Build LSTM model sederhana"""
    model = Sequential([
        LSTM(32, return_sequences=True, input_shape=input_shape),
        Dropout(0.1),
        LSTM(16, return_sequences=False),
        Dropout(0.1),
        Dense(8, activation='relu'),
        Dense(1)
    ])
    
    optimizer = AdamW(learning_rate=0.001, weight_decay=1e-5)
    model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
    
    return model


def train_and_evaluate(data, period_name):
    """Train dan evaluate model untuk satu periode agregasi"""
    print(f"\n  Training LSTM for {period_name}...")
    
    X_train, y_train = data['X_train'], data['y_train']
    X_val, y_val = data['X_val'], data['y_val']
    X_test, y_test = data['X_test'], data['y_test']
    
    input_shape = (X_train.shape[1], X_train.shape[2])
    model = build_lstm_model(input_shape)
    
    callbacks = [
        EarlyStopping(monitor='val_loss', patience=PATIENCE_EARLY, restore_best_weights=True, verbose=0),
        ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=PATIENCE_LR, verbose=0)
    ]
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        callbacks=callbacks,
        verbose=0
    )
    
    # Evaluate
    y_pred_scaled = model.predict(X_test, verbose=0).flatten()
    
    y_test_inv = data['target_scaler'].inverse_transform(y_test.reshape(-1, 1)).flatten()
    y_pred_inv = data['target_scaler'].inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
    y_pred_inv = np.clip(y_pred_inv, 0, None)
    
    mae = mean_absolute_error(y_test_inv, y_pred_inv)
    rmse = np.sqrt(mean_squared_error(y_test_inv, y_pred_inv))
    
    # MAPE (handle zeros)
    mask = y_test_inv != 0
    if mask.sum() > 0:
        mape = np.mean(np.abs((y_test_inv[mask] - y_pred_inv[mask]) / y_test_inv[mask])) * 100
    else:
        mape = np.nan
    
    # sMAPE
    denominator = (np.abs(y_test_inv) + np.abs(y_pred_inv)) / 2
    mask_smape = denominator != 0
    if mask_smape.sum() > 0:
        smape = np.mean(np.abs(y_test_inv[mask_smape] - y_pred_inv[mask_smape]) / denominator[mask_smape]) * 100
    else:
        smape = np.nan
    
    epochs_trained = len(history.history['loss'])
    final_val_loss = history.history['val_loss'][-1]
    
    print(f"    Epochs: {epochs_trained}, Val Loss: {final_val_loss:.4f}")
    print(f"    MAE: {mae:.4f}, RMSE: {rmse:.4f}, MAPE: {mape:.2f}%, sMAPE: {smape:.2f}%")
    
    return {
        'MAE': mae,
        'RMSE': rmse,
        'MAPE': mape,
        'sMAPE': smape,
        'epochs': epochs_trained,
        'val_loss': final_val_loss,
        'test_samples': len(y_test),
        'y_test': y_test_inv,
        'y_pred': y_pred_inv
    }


# ============================================================================
# FUNGSI VISUALISASI
# ============================================================================

def create_comparison_visualization(results, report_dir):
    """Buat visualisasi perbandingan antar periode agregasi"""
    print("\n" + "=" * 70)
    print("MEMBUAT VISUALISASI PERBANDINGAN")
    print("=" * 70)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    periods = list(results.keys())
    
    # 1. MAE Comparison
    ax1 = axes[0, 0]
    mae_values = [results[p]['MAE'] for p in periods]
    bars1 = ax1.bar(periods, mae_values, color=['#3498db', '#e74c3c', '#2ecc71'], edgecolor='black')
    ax1.set_ylabel('MAE')
    ax1.set_title('MAE by Aggregation Period')
    ax1.grid(True, alpha=0.3, axis='y')
    for bar, val in zip(bars1, mae_values):
        ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                f'{val:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # 2. RMSE Comparison
    ax2 = axes[0, 1]
    rmse_values = [results[p]['RMSE'] for p in periods]
    bars2 = ax2.bar(periods, rmse_values, color=['#3498db', '#e74c3c', '#2ecc71'], edgecolor='black')
    ax2.set_ylabel('RMSE')
    ax2.set_title('RMSE by Aggregation Period')
    ax2.grid(True, alpha=0.3, axis='y')
    for bar, val in zip(bars2, rmse_values):
        ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                f'{val:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # 3. sMAPE Comparison
    ax3 = axes[1, 0]
    smape_values = [results[p]['sMAPE'] for p in periods]
    bars3 = ax3.bar(periods, smape_values, color=['#3498db', '#e74c3c', '#2ecc71'], edgecolor='black')
    ax3.set_ylabel('sMAPE (%)')
    ax3.set_title('sMAPE by Aggregation Period')
    ax3.grid(True, alpha=0.3, axis='y')
    for bar, val in zip(bars3, smape_values):
        if not np.isnan(val):
            ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
                    f'{val:.1f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    # 4. Actual vs Predicted for each period
    ax4 = axes[1, 1]
    colors = ['#3498db', '#e74c3c', '#2ecc71']
    for i, period in enumerate(periods):
        y_test = results[period]['y_test']
        y_pred = results[period]['y_pred']
        ax4.scatter(y_test, y_pred, alpha=0.5, label=period, color=colors[i], s=30)
    
    # Perfect prediction line
    all_vals = []
    for p in periods:
        all_vals.extend(results[p]['y_test'])
        all_vals.extend(results[p]['y_pred'])
    max_val = max(all_vals) if all_vals else 10
    ax4.plot([0, max_val], [0, max_val], 'k--', alpha=0.5, label='Perfect')
    
    ax4.set_xlabel('Actual')
    ax4.set_ylabel('Predicted')
    ax4.set_title('Actual vs Predicted by Aggregation Period')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    output_path = os.path.join(report_dir, '16_aggregation_experiment.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [OK] Saved: {output_path}")


def save_results(results, report_dir):
    """Simpan hasil eksperimen ke CSV"""
    rows = []
    for period, metrics in results.items():
        row = {
            'Aggregation_Period': period,
            'MAE': metrics['MAE'],
            'RMSE': metrics['RMSE'],
            'MAPE': metrics['MAPE'],
            'sMAPE': metrics['sMAPE'],
            'Epochs_Trained': metrics['epochs'],
            'Final_Val_Loss': metrics['val_loss'],
            'Test_Samples': metrics['test_samples']
        }
        rows.append(row)
    
    df = pd.DataFrame(rows)
    output_path = os.path.join(report_dir, 'aggregation_experiment_results.csv')
    df.to_csv(output_path, index=False)
    print(f"  [OK] Saved: {output_path}")
    
    return df


# ============================================================================
# MAIN
# ============================================================================

def main():
    print()
    print("=" * 70)
    print("EKSPERIMEN AGREGASI MULTI-PERIODE")
    print("Membandingkan: Harian vs 3-Hari vs Mingguan")
    print("=" * 70)
    
    # Load data
    print("\n[1] LOADING DATA...")
    df_raw = load_raw_data()
    
    # Run experiment for each aggregation period
    print("\n[2] RUNNING EXPERIMENTS...")
    results = {}
    
    for period_name, period_days in AGGREGATION_PERIODS.items():
        print(f"\n{'='*50}")
        print(f"EXPERIMENT: {period_name.upper()} AGGREGATION")
        print(f"{'='*50}")
        
        # Aggregate data
        df_agg = aggregate_data(df_raw, period_days, period_name)
        
        # Create features
        df_feat = create_features(df_agg)
        print(f"  After feature engineering: {len(df_feat)} rows")
        
        # Prepare LSTM data
        lstm_data = prepare_lstm_data(df_feat, seq_length=SEQUENCE_LENGTH)
        
        if lstm_data is None:
            print(f"  SKIPPED: Not enough data for {period_name}")
            continue
        
        print(f"  Train: {lstm_data['X_train'].shape}, Test: {lstm_data['X_test'].shape}")
        
        # Train and evaluate
        result = train_and_evaluate(lstm_data, period_name)
        results[period_name] = result
    
    if len(results) < 2:
        print("\n[ERROR] Not enough successful experiments to compare")
        return
    
    # Create visualization
    print("\n[3] CREATING VISUALIZATION...")
    create_comparison_visualization(results, REPORT_DIR)
    
    # Save results
    print("\n[4] SAVING RESULTS...")
    df_results = save_results(results, REPORT_DIR)
    
    # Summary
    print("\n" + "=" * 70)
    print("RINGKASAN EKSPERIMEN UNTUK BAB IV")
    print("=" * 70)
    
    print("\nPERBANDINGAN METRIK:")
    print("-" * 60)
    print(f"{'Period':<15} {'MAE':<10} {'RMSE':<10} {'sMAPE':<10}")
    print("-" * 60)
    
    best_mae = min(results.values(), key=lambda x: x['MAE'])
    best_period = [k for k, v in results.items() if v['MAE'] == best_mae['MAE']][0]
    
    for period, metrics in results.items():
        marker = " <-- BEST" if period == best_period else ""
        print(f"{period:<15} {metrics['MAE']:<10.4f} {metrics['RMSE']:<10.4f} {metrics['sMAPE']:<10.2f}%{marker}")
    
    print("-" * 60)
    
    print(f"""
TEMUAN PENTING:
  1. Agregasi {best_period} memberikan MAE terendah ({best_mae['MAE']:.4f})
  2. Perbandingan ini menunjukkan trade-off antara granularitas dan akurasi
  3. Data intermittent (banyak nilai 0) dapat ditangani lebih baik dengan agregasi lebih besar
  
REKOMENDASI UNTUK DISKUSI BAB IV:
  - Bahas mengapa periode agregasi tertentu lebih baik
  - Diskusikan implikasi praktis untuk bisnis (prediksi harian vs mingguan)
  - Jelaskan trade-off: granularitas vs stabilitas prediksi
    """)
    
    print("=" * 70)
    print("EKSPERIMEN AGREGASI SELESAI!")
    print("=" * 70)


if __name__ == "__main__":
    main()
