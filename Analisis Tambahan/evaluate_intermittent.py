import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from keras.models import load_model
from sklearn.metrics import mean_absolute_error, mean_squared_error

# ============================================================================
# KONFIGURASI
# ============================================================================

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
MODEL_DIR = os.path.join(PROJECT_ROOT, 'models')
DATA_DIR = os.path.join(PROJECT_ROOT, 'data', 'final')
REPORT_DIR = os.path.join(PROJECT_ROOT, 'reports')
LOG_DIR = os.path.join(PROJECT_ROOT, 'Log')

os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)

HORIZON = 1

# ============================================================================
# FUNGSI EVALUASI
# ============================================================================

def load_data_and_model(horizon):
    """Load model dan data untuk horizon tertentu"""
    model_path = os.path.join(MODEL_DIR, f'lstm_model_h{horizon}.keras')
    data_path = os.path.join(MODEL_DIR, f'lstm_data_h{horizon}.pkl')
    
    print(f"Loading model: {model_path}")
    model = load_model(model_path)
    
    print(f"Loading data: {data_path}")
    with open(data_path, 'rb') as f:
        data = pickle.load(f)
    
    return model, data


def calculate_metrics(y_true, y_pred, prefix=""):
    """Hitung berbagai metrik evaluasi"""
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    
    # MAPE (handle division by zero)
    mask = y_true != 0
    if mask.sum() > 0:
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    else:
        mape = np.nan
    
    # sMAPE (symmetric MAPE - more robust)
    denominator = (np.abs(y_true) + np.abs(y_pred)) / 2
    mask_smape = denominator != 0
    if mask_smape.sum() > 0:
        smape = np.mean(np.abs(y_true[mask_smape] - y_pred[mask_smape]) / denominator[mask_smape]) * 100
    else:
        smape = np.nan
    
    return {
        f'{prefix}MAE': mae,
        f'{prefix}RMSE': rmse,
        f'{prefix}MAPE': mape,
        f'{prefix}sMAPE': smape,
        f'{prefix}Count': len(y_true)
    }


def evaluate_by_demand_type(model, data, threshold=0):
    """
    Evaluasi terpisah untuk:
    1. Zero-demand days (hari tanpa transaksi)
    2. Non-zero demand days (hari dengan transaksi)
    3. Low-demand days (1-5 transaksi)
    4. High-demand days (>5 transaksi)
    """
    print("\n" + "=" * 70)
    print("EVALUASI BERDASARKAN TIPE DEMAND")
    print("=" * 70)
    
    X_test = data['X_test']
    y_test_scaled = data['y_test']
    target_scaler = data['target_scaler']
    
    # Prediksi
    y_pred_scaled = model.predict(X_test, verbose=0).flatten()
    
    # Inverse transform ke skala asli
    y_test = target_scaler.inverse_transform(y_test_scaled.reshape(-1, 1)).flatten()
    y_pred = target_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).flatten()
    
    # Clip prediksi negatif ke 0
    y_pred = np.clip(y_pred, 0, None)
    
    # Kategorisasi berdasarkan nilai aktual
    zero_mask = y_test == 0
    nonzero_mask = y_test > 0
    low_mask = (y_test > 0) & (y_test <= 5)
    high_mask = y_test > 5
    
    results = {}
    
    # 1. Overall metrics
    print("\n[1] METRIK KESELURUHAN (GLOBAL)")
    overall = calculate_metrics(y_test, y_pred, "Overall_")
    results['Overall'] = overall
    for k, v in overall.items():
        if 'Count' in k:
            print(f"    {k}: {v}")
        else:
            print(f"    {k}: {v:.4f}")
    
    # 2. Zero-demand days
    print("\n[2] HARI TANPA TRANSAKSI (Zero-Demand)")
    if zero_mask.sum() > 0:
        zero_metrics = calculate_metrics(y_test[zero_mask], y_pred[zero_mask], "Zero_")
        results['Zero_Demand'] = zero_metrics
        for k, v in zero_metrics.items():
            if 'Count' in k:
                print(f"    {k}: {v}")
            else:
                print(f"    {k}: {v:.4f}")
        
        # Analisis khusus: apakah model memprediksi 0 dengan benar?
        pred_zero_correct = (y_pred[zero_mask] < 0.5).sum()
        print(f"    Prediksi mendekati 0 (< 0.5): {pred_zero_correct}/{zero_mask.sum()} ({pred_zero_correct/zero_mask.sum()*100:.1f}%)")
        print(f"    Rata-rata prediksi pada hari 0: {y_pred[zero_mask].mean():.2f}")
    else:
        print("    Tidak ada hari tanpa transaksi di test set")
        results['Zero_Demand'] = None
    
    # 3. Non-zero demand days
    print("\n[3] HARI DENGAN TRANSAKSI (Non-Zero Demand)")
    if nonzero_mask.sum() > 0:
        nonzero_metrics = calculate_metrics(y_test[nonzero_mask], y_pred[nonzero_mask], "NonZero_")
        results['NonZero_Demand'] = nonzero_metrics
        for k, v in nonzero_metrics.items():
            if 'Count' in k:
                print(f"    {k}: {v}")
            else:
                print(f"    {k}: {v:.4f}")
    else:
        print("    Tidak ada hari dengan transaksi di test set")
        results['NonZero_Demand'] = None
    
    # 4. Low-demand days (1-5 transaksi)
    print("\n[4] HARI TRANSAKSI RENDAH (1-5 transaksi)")
    if low_mask.sum() > 0:
        low_metrics = calculate_metrics(y_test[low_mask], y_pred[low_mask], "Low_")
        results['Low_Demand'] = low_metrics
        for k, v in low_metrics.items():
            if 'Count' in k:
                print(f"    {k}: {v}")
            else:
                print(f"    {k}: {v:.4f}")
    else:
        print("    Tidak ada hari dengan transaksi rendah di test set")
        results['Low_Demand'] = None
    
    # 5. High-demand days (>5 transaksi)
    print("\n[5] HARI TRANSAKSI TINGGI (>5 transaksi)")
    if high_mask.sum() > 0:
        high_metrics = calculate_metrics(y_test[high_mask], y_pred[high_mask], "High_")
        results['High_Demand'] = high_metrics
        for k, v in high_metrics.items():
            if 'Count' in k:
                print(f"    {k}: {v}")
            else:
                print(f"    {k}: {v:.4f}")
    else:
        print("    Tidak ada hari dengan transaksi tinggi di test set")
        results['High_Demand'] = None
    
    return results, y_test, y_pred, {
        'zero': zero_mask,
        'nonzero': nonzero_mask,
        'low': low_mask,
        'high': high_mask
    }


def create_visualization(y_test, y_pred, masks, report_dir):
    """Buat visualisasi evaluasi intermittent demand"""
    print("\n" + "=" * 70)
    print("MEMBUAT VISUALISASI")
    print("=" * 70)
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # 1. Scatter plot: Actual vs Predicted (keseluruhan)
    ax1 = axes[0, 0]
    ax1.scatter(y_test, y_pred, alpha=0.5, edgecolors='none', s=30)
    max_val = max(y_test.max(), y_pred.max())
    ax1.plot([0, max_val], [0, max_val], 'r--', label='Perfect prediction')
    ax1.set_xlabel('Actual')
    ax1.set_ylabel('Predicted')
    ax1.set_title('Actual vs Predicted (Overall)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Scatter plot: Colored by demand type
    ax2 = axes[0, 1]
    if masks['zero'].sum() > 0:
        ax2.scatter(y_test[masks['zero']], y_pred[masks['zero']], 
                   alpha=0.6, label=f"Zero ({masks['zero'].sum()})", color='red', s=40)
    if masks['low'].sum() > 0:
        ax2.scatter(y_test[masks['low']], y_pred[masks['low']], 
                   alpha=0.6, label=f"Low 1-5 ({masks['low'].sum()})", color='orange', s=40)
    if masks['high'].sum() > 0:
        ax2.scatter(y_test[masks['high']], y_pred[masks['high']], 
                   alpha=0.6, label=f"High >5 ({masks['high'].sum()})", color='green', s=40)
    ax2.plot([0, max_val], [0, max_val], 'k--', alpha=0.5)
    ax2.set_xlabel('Actual')
    ax2.set_ylabel('Predicted')
    ax2.set_title('Actual vs Predicted (By Demand Type)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. Error distribution by demand type
    ax3 = axes[1, 0]
    errors_data = []
    labels = []
    colors = []
    
    if masks['zero'].sum() > 0:
        errors_data.append(y_pred[masks['zero']] - y_test[masks['zero']])
        labels.append('Zero')
        colors.append('red')
    if masks['low'].sum() > 0:
        errors_data.append(y_pred[masks['low']] - y_test[masks['low']])
        labels.append('Low (1-5)')
        colors.append('orange')
    if masks['high'].sum() > 0:
        errors_data.append(y_pred[masks['high']] - y_test[masks['high']])
        labels.append('High (>5)')
        colors.append('green')
    
    if errors_data:
        bp = ax3.boxplot(errors_data, labels=labels, patch_artist=True)
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
    ax3.axhline(y=0, color='black', linestyle='--', alpha=0.5)
    ax3.set_ylabel('Prediction Error (Pred - Actual)')
    ax3.set_title('Error Distribution by Demand Type')
    ax3.grid(True, alpha=0.3, axis='y')
    
    # 4. Bar chart: MAE comparison
    ax4 = axes[1, 1]
    categories = []
    mae_values = []
    bar_colors = []
    
    if masks['zero'].sum() > 0:
        categories.append('Zero')
        mae_values.append(mean_absolute_error(y_test[masks['zero']], y_pred[masks['zero']]))
        bar_colors.append('red')
    if masks['low'].sum() > 0:
        categories.append('Low (1-5)')
        mae_values.append(mean_absolute_error(y_test[masks['low']], y_pred[masks['low']]))
        bar_colors.append('orange')
    if masks['high'].sum() > 0:
        categories.append('High (>5)')
        mae_values.append(mean_absolute_error(y_test[masks['high']], y_pred[masks['high']]))
        bar_colors.append('green')
    categories.append('Overall')
    mae_values.append(mean_absolute_error(y_test, y_pred))
    bar_colors.append('blue')
    
    bars = ax4.bar(categories, mae_values, color=bar_colors, alpha=0.7, edgecolor='black')
    ax4.set_ylabel('MAE')
    ax4.set_title('MAE Comparison by Demand Type')
    ax4.grid(True, alpha=0.3, axis='y')
    
    # Add value labels on bars
    for bar, val in zip(bars, mae_values):
        ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1, 
                f'{val:.2f}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    
    output_path = os.path.join(report_dir, '15_intermittent_evaluation.png')
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  [OK] Saved: {output_path}")


def save_report(results, report_dir):
    """Simpan hasil evaluasi ke CSV"""
    rows = []
    for category, metrics in results.items():
        if metrics:
            row = {'Category': category}
            row.update(metrics)
            rows.append(row)
    
    df = pd.DataFrame(rows)
    output_path = os.path.join(report_dir, 'intermittent_evaluation_results.csv')
    df.to_csv(output_path, index=False)
    print(f"  [OK] Saved: {output_path}")
    
    return df


# ============================================================================
# MAIN
# ============================================================================

def main():
    print()
    print("=" * 70)
    print("EVALUASI INTERMITTENT DEMAND - LSTM H-1")
    print("Analisis Performa pada Zero vs Non-Zero Demand Days")
    print("=" * 70)
    
    try:
        model, data = load_data_and_model(HORIZON)
        
        # Evaluasi berdasarkan tipe demand
        results, y_test, y_pred, masks = evaluate_by_demand_type(model, data)
        
        # Buat visualisasi
        create_visualization(y_test, y_pred, masks, REPORT_DIR)
        
        # Simpan laporan
        df_results = save_report(results, REPORT_DIR)
        
        # Summary untuk Bab IV
        print("\n" + "=" * 70)
        print("RINGKASAN UNTUK BAB IV SKRIPSI")
        print("=" * 70)
        
        zero_count = masks['zero'].sum()
        nonzero_count = masks['nonzero'].sum()
        total = len(y_test)
        
        summary_text = f"""
DISTRIBUSI DATA TEST:
  - Total hari: {total}
  - Hari tanpa transaksi (zero-demand): {zero_count} ({zero_count/total*100:.1f}%)
  - Hari dengan transaksi (non-zero): {nonzero_count} ({nonzero_count/total*100:.1f}%)

TEMUAN PENTING:
  1. Model LSTM memiliki performa yang berbeda pada hari dengan/tanpa transaksi
  2. Evaluasi terpisah menunjukkan karakteristik error yang berbeda
  3. Informasi ini penting untuk interpretasi hasil prediksi
"""
        print(summary_text)
        
        # Simpan ke Log
        log_path = os.path.join(LOG_DIR, 'intermittent_evaluation_summary.txt')
        with open(log_path, 'w', encoding='utf-8') as f:
            f.write(summary_text)
        print(f"[OK] Ringkasan disimpan ke: {log_path}")
        
        print("=" * 70)
        print("EVALUASI INTERMITTENT DEMAND SELESAI!")
        print("=" * 70)
        
    except FileNotFoundError as e:
        print(f"\n[ERROR] {str(e)}")
        print("Pastikan anda sudah menjalankan 'python train_lstm.py' terlebih dahulu.")


if __name__ == "__main__":
    main()
