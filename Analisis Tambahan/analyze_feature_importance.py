import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
from keras.models import load_model
from sklearn.metrics import mean_absolute_error

# ============================================================================
# KONFIGURASI
# ============================================================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
MODEL_DIR = os.path.join(PROJECT_ROOT, 'models')
REPORTS_DIR = os.path.join(PROJECT_ROOT, 'reports')
LOG_DIR = os.path.join(PROJECT_ROOT, 'Log')

os.makedirs(LOG_DIR, exist_ok=True)

# Horizon yang akan dianalisis (biasanya H-1 paling representatif)
HORIZON = 1

def load_data_and_model(horizon):
    """Load model dan data untuk analisis"""
    model_path = os.path.join(MODEL_DIR, f'lstm_model_h{horizon}.keras')
    data_path = os.path.join(MODEL_DIR, f'lstm_data_h{horizon}.pkl')
    
    if not os.path.exists(model_path) or not os.path.exists(data_path):
        raise FileNotFoundError(f"Model atau data H-{horizon} tidak ditemukan. Pastikan sudah menjalankan training.")
    
    print(f"Loading Model: {model_path}")
    model = load_model(model_path)
    
    print(f"Loading Data: {data_path}")
    with open(data_path, 'rb') as f:
        data = pickle.load(f)
        
    return model, data

def permutation_importance(model, X_test, y_test, feature_names, metric=mean_absolute_error):
    """
    Menghitung Permutation Importance untuk model LSTM
    """
    # 1. Baseline score
    y_pred_baseline = model.predict(X_test, verbose=0)
    baseline_score = metric(y_test, y_pred_baseline)
    print(f"Baseline MAE: {baseline_score:.6f}")
    
    importances = []
    
    # 2. Permute each feature
    print(f"\nMenghitung Feature Importance (Permutation) untuk {len(feature_names)} fitur...")
    for i in range(X_test.shape[2]):
        print(f"  [{i+1}/{X_test.shape[2]}] Menganalisis: {feature_names[i]}...")
        # Copy X_test
        X_permuted = X_test.copy()
        
        # Shuffle values for feature i across all samples and timesteps
        # Kita acak urutan sampel untuk fitur spesifik tersebut
        save_col = X_permuted[:, :, i].copy()
        # Flat shuffle
        flat_col = save_col.flatten()
        np.random.shuffle(flat_col)
        X_permuted[:, :, i] = flat_col.reshape(save_col.shape)
        
        # Predict with permuted data
        y_pred_permuted = model.predict(X_permuted, verbose=0)
        permuted_score = metric(y_test, y_pred_permuted)
        
        # Importance = kenaikan error
        importance = permuted_score - baseline_score
        importances.append(importance)
        
    # Create DataFrame
    df_importance = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values(by='Importance', ascending=False)
    
    return df_importance

def plot_importance(df_importance, top_n=20):
    """Plot feature importance"""
    plt.figure(figsize=(12, 8))
    
    # Ambil top N
    df_plot = df_importance.head(top_n)
    
    sns.barplot(x='Importance', y='Feature', data=df_plot, palette='viridis')
    
    plt.title(f'Top {top_n} Feature Importance (Permutation) - LSTM H-{HORIZON}', fontsize=14, fontweight='bold')
    plt.xlabel('Peningkatan MAE (Semakin tinggi = Semakin Penting)', fontsize=12)
    plt.ylabel('Fitur', fontsize=12)
    plt.grid(axis='x', linestyle='--', alpha=0.7)
    
    # Save plot
    output_path = os.path.join(REPORTS_DIR, '14_feature_importance.png')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.show()
    print(f"\n[OK] Plot disimpan ke: {output_path}")

def main():
    print("=" * 70)
    print("ANALISIS FEATURE IMPORTANCE - LSTM")
    print("=" * 70)
    
    try:
        model, data = load_data_and_model(HORIZON)
        
        X_test = data['X_test'][:50]  # Gunakan subset untuk kecepatan
        y_test = data['y_test'][:50]
        feature_names = data['feature_cols']
        
        # Hitung importance
        df_importance = permutation_importance(model, X_test, y_test, feature_names)
        
        # Simpan ke CSV
        csv_path = os.path.join(REPORTS_DIR, 'feature_importance_results.csv')
        df_importance.to_csv(csv_path, index=False)
        print(f"\n[OK] Hasil lengkap disimpan ke: {csv_path}")
        
        # Tampilkan 10 besar
        print("\nTOP 10 FITUR PALING BERPENGARUH:")
        top_10_str = df_importance.head(10).to_string(index=False)
        print(top_10_str)
        
        # Simpan ringkasan ke Log
        log_path = os.path.join(LOG_DIR, 'feature_importance_summary.txt')
        with open(log_path, 'w', encoding='utf-8') as f:
            f.write("TOP 10 FITUR PALING BERPENGARUH (LSTM H-1)\n")
            f.write("=" * 50 + "\n")
            f.write(top_10_str)
        print(f"[OK] Ringkasan disimpan ke: {log_path}")
        
        # Plot
        plot_importance(df_importance)
        
        print("\n" + "=" * 70)
        print("ANALISIS SELESAI!")
        print("=" * 70)
        
    except Exception as e:
        print(f"\n[ERROR] {str(e)}")
        print("Pastikan anda sudah menjalankan 'python train_lstm.py' terlebih dahulu.")

if __name__ == "__main__":
    print("Mulai script...")
    main()
