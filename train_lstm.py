import os
import pickle
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import tensorflow as tf
from keras.models import Sequential, load_model
from keras.layers import LSTM, Dense, Dropout, Input
from keras.optimizers import AdamW
from keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from sklearn.metrics import mean_squared_error, mean_absolute_error

import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# KONFIGURASI
# ============================================================================

# Get script directory for relative path resolution
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, '..', '..'))

# Paths
MODEL_DIR = os.path.join(PROJECT_ROOT, 'models')
REPORTS_DIR = os.path.join(PROJECT_ROOT, 'reports')
LOG_DIR = os.path.join(PROJECT_ROOT, 'Log')

# Multi-horizon
HORIZONS = [1, 7, 30]

# Model hyperparameters
LSTM_UNITS_1 = 64
LSTM_UNITS_2 = 32
DROPOUT_RATE = 0.1
LEARNING_RATE = 0.001

# Training parameters
EPOCHS = 150
BATCH_SIZE = 32  # Batch lebih besar untuk gradien lebih stabil
PATIENCE_EARLY_STOP = 20
PATIENCE_LR_REDUCE = 7

# Buat folder jika belum ada
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(REPORTS_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

# ============================================================================
# FUNGSI UTILITAS
# ============================================================================

def load_prepared_data(horizon):
    """Load data yang sudah dipreparasi untuk horizon tertentu"""
    filepath = os.path.join(MODEL_DIR, f'lstm_data_h{horizon}.pkl')
    print(f"Loading: {filepath}")
    
    with open(filepath, 'rb') as f:
        data = pickle.load(f)
    
    print(f"  X_train shape: {data['X_train'].shape}")
    print(f"  y_train shape: {data['y_train'].shape}")
    
    return data


def build_lstm_model(input_shape, lstm_units_1=64, lstm_units_2=32, 
                     dropout_rate=0.2, learning_rate=0.001, weight_decay=1e-5):
    """Build LSTM model architecture"""
    
    model = Sequential([
        Input(shape=input_shape),
        LSTM(lstm_units_1, activation='relu', return_sequences=True),
        Dropout(dropout_rate),
        LSTM(lstm_units_2, activation='relu', return_sequences=False),
        Dropout(dropout_rate),
        Dense(16, activation='relu'),
        Dense(1)
    ])
    
    # AdamW optimizer dengan weight decay untuk mencegah local minima
    optimizer = AdamW(learning_rate=learning_rate, weight_decay=weight_decay)
    model.compile(optimizer=optimizer, loss='mse', metrics=['mae'])
    
    return model


def create_callbacks(model_filepath, patience_early=PATIENCE_EARLY_STOP, patience_lr_reduce=PATIENCE_LR_REDUCE):
    """Create training callbacks"""
    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=patience_early,
            restore_best_weights=True,
            verbose=1
        ),
        ModelCheckpoint(
            filepath=model_filepath,
            monitor='val_loss',
            save_best_only=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=patience_lr_reduce,
            min_lr=1e-6,
            verbose=1
        )
    ]
    return callbacks


def evaluate_model(model, X_test, y_test, target_scaler):
    """Evaluate model dan hitung metrics"""
    
    y_pred_scaled = model.predict(X_test, verbose=0)
    
    y_test_inv = target_scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
    y_pred_inv = target_scaler.inverse_transform(y_pred_scaled).flatten()
    
    mse = mean_squared_error(y_test_inv, y_pred_inv)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_test_inv, y_pred_inv)
    
    mask = y_test_inv != 0
    if mask.sum() > 0:
        mape = np.mean(np.abs((y_test_inv[mask] - y_pred_inv[mask]) / y_test_inv[mask])) * 100
    else:
        mape = 0
    
    return {
        'mse': mse,
        'rmse': rmse,
        'mae': mae,
        'mape': mape,
        'y_test': y_test_inv,
        'y_pred': y_pred_inv
    }


def plot_all_training_histories(all_histories):
    """Plot training history untuk semua horizons"""
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    for i, horizon in enumerate(HORIZONS):
        ax = axes[i]
        history = all_histories[horizon]
        
        ax.plot(history['loss'], label='Train', linewidth=2)
        ax.plot(history['val_loss'], label='Validation', linewidth=2)
        ax.set_title(f'H-{horizon} Model Loss', fontsize=12, fontweight='bold')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss (MSE)')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{REPORTS_DIR}/12_multi_horizon_training.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [OK] Saved: 12_multi_horizon_training.png")


def plot_all_predictions(all_metrics):
    """Plot predictions vs actual untuk semua horizons"""
    
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    for i, horizon in enumerate(HORIZONS):
        ax = axes[i]
        m = all_metrics[horizon]
        
        ax.plot(m['y_test'], label='Aktual', linewidth=2, marker='o', markersize=2)
        ax.plot(m['y_pred'], label='Prediksi', linewidth=2, linestyle='--', marker='x', markersize=2)
        ax.set_title(f'H-{horizon}: MAPE={m["mape"]:.1f}%', fontsize=12, fontweight='bold')
        ax.set_xlabel('Sample')
        ax.set_ylabel('Jumlah Transaksi')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{REPORTS_DIR}/13_multi_horizon_predictions.png', dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [OK] Saved: 13_multi_horizon_predictions.png")


# ============================================================================
# MAIN TRAINING
# ============================================================================

def train_model_for_horizon(horizon):
    """Train satu model untuk horizon tertentu"""
    
    print(f"\n{'='*70}")
    print(f"TRAINING MODEL H-{horizon}")
    print(f"{'='*70}")
    
    # Load data
    data = load_prepared_data(horizon)
    
    X_train = data['X_train']
    y_train = data['y_train']
    X_val = data['X_val']
    y_val = data['y_val']
    X_test = data['X_test']
    y_test = data['y_test']
    target_scaler = data['target_scaler']
    
    input_shape = (X_train.shape[1], X_train.shape[2])
    
    # Konfigurasi hyperparameter per horizon
    lstm_units_1 = LSTM_UNITS_1
    lstm_units_2 = LSTM_UNITS_2
    dropout_rate = DROPOUT_RATE
    patience_early = PATIENCE_EARLY_STOP
    patience_lr = PATIENCE_LR_REDUCE
    batch_size = BATCH_SIZE
    
    if horizon == 30:
        # H-30: Samakan arsitektur dengan H-1/H-7, tambah regularisasi
        lstm_units_1 = 64
        lstm_units_2 = 32
        dropout_rate = 0.2
        patience_early = 30
        batch_size = 32  # Batch besar untuk gradien stabil
    
    # Build model
    print(f"\nBuilding model (input shape: {input_shape})...")
    model = build_lstm_model(
        input_shape=input_shape,
        lstm_units_1=lstm_units_1,
        lstm_units_2=lstm_units_2,
        dropout_rate=dropout_rate,
        learning_rate=LEARNING_RATE
    )
    
    # Simpan model summary ke file teks untuk dokumentasi
    summary_lines = []
    model.summary(print_fn=lambda x: summary_lines.append(x))
    
    # Tampilkan summary langsung di terminal
    print(f"\nMODEL SUMMARY H-{horizon}:")
    for line in summary_lines:
        print(line)
    
    summary_text = "\n".join(summary_lines)
    summary_path = os.path.join(LOG_DIR, f'lstm_model_h{horizon}_summary.txt')
    with open(summary_path, 'w', encoding='utf-8') as f:
        f.write(summary_text)
    print(f"  [OK] Saved model summary: {summary_path}")
    
    # Callbacks
    model_filepath = os.path.join(MODEL_DIR, f'lstm_model_h{horizon}.keras')
    callbacks = create_callbacks(model_filepath, patience_early=patience_early, patience_lr_reduce=patience_lr)
    
    # Train
    print(f"\nTraining (epochs={EPOCHS}, batch={batch_size})...")
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=EPOCHS,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1
    )
    
    # Evaluate
    print("\nEvaluating...")
    best_model = load_model(model_filepath)
    metrics = evaluate_model(best_model, X_test, y_test, target_scaler)
    
    print(f"\n[RESULTS] H-{horizon}:")
    print(f"   RMSE: {metrics['rmse']:.4f}")
    print(f"   MAE:  {metrics['mae']:.4f}")
    print(f"   MAPE: {metrics['mape']:.2f}%")
    
    return history.history, metrics


def main():
    """Main function untuk training semua models"""
    
    print()
    print("=" * 70)
    print("LSTM MULTI-HORIZON TRAINING")
    print("Prediksi Penjualan Produk Digital - My Fastbiller")
    print("=" * 70)
    print(f"Timestamp: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Horizons: H-{HORIZONS[0]}, H-{HORIZONS[1]}, H-{HORIZONS[2]}")
    
    all_histories = {}
    all_metrics = {}
    
    # Train each model
    for horizon in HORIZONS:
        history, metrics = train_model_for_horizon(horizon)
        all_histories[horizon] = history
        all_metrics[horizon] = metrics
    
    # Plot results
    print("\n" + "=" * 70)
    print("SAVING VISUALIZATIONS")
    print("=" * 70)
    
    plot_all_training_histories(all_histories)
    plot_all_predictions(all_metrics)
    
    # Save all metrics
    metrics_file = os.path.join(MODEL_DIR, 'metrics_all_horizons.pkl')
    with open(metrics_file, 'wb') as f:
        pickle.dump(all_metrics, f)
    print(f"  [OK] Saved: metrics_all_horizons.pkl")
    
    # Summary
    print("\n" + "=" * 70)
    print("TRAINING COMPLETE - ALL HORIZONS")
    print("=" * 70)
    
    print(f"\n[PERFORMANCE SUMMARY]:\n")
    print(f"{'Horizon':<10} {'RMSE':<10} {'MAE':<10} {'MAPE':<10} {'Status':<15}")
    print("-" * 55)
    
    for horizon in HORIZONS:
        m = all_metrics[horizon]
        status = "[++] Excellent" if m['mape'] < 10 else ("[+] Good" if m['mape'] < 20 else ("[-] Fair" if m['mape'] < 30 else "[--] Poor"))
        print(f"H-{horizon:<8} {m['rmse']:<10.2f} {m['mae']:<10.2f} {m['mape']:<10.2f}% {status}")
    
    print("\n[Output Files]:")
    for horizon in HORIZONS:
        print(f"  - lstm_model_h{horizon}.keras")
    print(f"  - metrics_all_horizons.pkl")
    print(f"  - 12_multi_horizon_training.png")
    print(f"  - 13_multi_horizon_predictions.png")
    
    print("\n" + "=" * 70)
    print("MULTI-HORIZON TRAINING SELESAI!")
    print("=" * 70)
    
    return all_metrics


if __name__ == "__main__":
    all_metrics = main()
