"""
Dashboard Prediksi Penjualan Produk Digital - My Fastbiller
Flask Application untuk visualisasi dan prediksi LSTM
"""

import os
import sys
import pickle
import json
from datetime import datetime, timedelta
from flask import Flask, render_template, jsonify, request
import pandas as pd
import numpy as np

# Path ke root project
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

app = Flask(__name__)
app.config['JSON_AS_ASCII'] = False

# ============================================================
# HELPER FUNCTIONS - Load Data
# ============================================================

def load_csv_data():
    """Load semua data CSV yang diperlukan"""
    data = {}
    
    # Time series total transaksi
    ts_total_path = os.path.join(ROOT_DIR, 'data', 'final', 'ts_total.csv')
    if os.path.exists(ts_total_path):
        data['ts_total'] = pd.read_csv(ts_total_path, parse_dates=['Tanggal'])
    
    # Time series dengan features
    ts_features_path = os.path.join(ROOT_DIR, 'data', 'final', 'ts_total_features.csv')
    if os.path.exists(ts_features_path):
        data['ts_features'] = pd.read_csv(ts_features_path, parse_dates=['Tanggal'])
    
    # Time series per kategori
    ts_kategori_path = os.path.join(ROOT_DIR, 'data', 'final', 'ts_per_kategori_jumlah.csv')
    if os.path.exists(ts_kategori_path):
        data['ts_kategori'] = pd.read_csv(ts_kategori_path, parse_dates=['Tanggal'])
    
    # Time series per kode produk
    ts_kode_path = os.path.join(ROOT_DIR, 'data', 'final', 'ts_per_kode_jumlah.csv')
    if os.path.exists(ts_kode_path):
        data['ts_kode'] = pd.read_csv(ts_kode_path, parse_dates=['Tanggal'])
    
    return data

def load_model_metrics():
    """Load metrics dari semua model"""
    metrics_path = os.path.join(ROOT_DIR, 'models', 'metrics_all_horizons.pkl')
    if os.path.exists(metrics_path):
        with open(metrics_path, 'rb') as f:
            return pickle.load(f)
    return {}

def load_predictions(horizon='h1'):
    """Load data prediksi untuk horizon tertentu"""
    pkl_path = os.path.join(ROOT_DIR, 'models', f'lstm_data_{horizon}.pkl')
    if os.path.exists(pkl_path):
        with open(pkl_path, 'rb') as f:
            return pickle.load(f)
    return None

# ============================================================
# API ENDPOINTS
# ============================================================

@app.route('/')
def dashboard():
    """Render halaman dashboard utama"""
    return render_template('dashboard.html')

@app.route('/api/kpis')
def get_kpis():
    """API untuk KPI utama dashboard"""
    data = load_csv_data()
    metrics = load_model_metrics()
    
    ts_total = data.get('ts_total', pd.DataFrame())
    
    # Prediksi besok (H-1)
    pred_h1 = load_predictions('h1')
    pred_tomorrow = 0
    if pred_h1 and 'y_pred' in pred_h1:
        pred_tomorrow = float(pred_h1['y_pred'][-1]) if len(pred_h1['y_pred']) > 0 else 0
    
    # Rata-rata harian
    avg_daily = float(ts_total['Jumlah_Transaksi'].mean()) if len(ts_total) > 0 else 0
    
    # MAPE dari metrics
    mape_h1 = float(metrics.get('h1', {}).get('MAPE', 0))
    mape_h7 = float(metrics.get('h7', {}).get('MAPE', 15.11))
    mape_h30 = float(metrics.get('h30', {}).get('MAPE', 0))
    
    # Prediksi 7 hari ke depan
    pred_h7 = load_predictions('h7')
    pred_7days = avg_daily * 7
    if pred_h7 and 'y_pred' in pred_h7:
        pred_7days = float(sum(pred_h7['y_pred'][-7:])) if len(pred_h7['y_pred']) >= 7 else avg_daily * 7
    
    # Estimasi nominal (rata-rata Rp 50.000 per transaksi)
    avg_nominal_per_trx = 50000
    pred_nominal_7days = pred_7days * avg_nominal_per_trx
    
    # Status keamanan stok (simulasi)
    current_balance = 10000000  # Rp 10 juta (simulasi saldo saat ini)
    recommended_deposit = pred_nominal_7days * 1.2  # 20% buffer
    
    if current_balance >= recommended_deposit:
        stock_status = 'success'
        stock_label = 'AMAN'
    elif current_balance >= recommended_deposit * 0.5:
        stock_status = 'warning'
        stock_label = 'WASPADA'
    else:
        stock_status = 'danger'
        stock_label = 'KRITIS'
    
    return jsonify({
        'pred_tomorrow': round(pred_tomorrow, 1),
        'mape_h1': round(mape_h1, 2),
        'mape_h7': round(mape_h7, 2),
        'mape_h30': round(mape_h30, 2),
        'stock_status': stock_status,
        'stock_label': stock_label,
        'avg_daily': round(avg_daily, 2),
        'total_days': int(len(ts_total)),
        'pred_7days': round(pred_7days, 1),
        'pred_nominal_7days': int(round(pred_nominal_7days, 0)),
        'recommended_deposit': int(round(recommended_deposit, 0)),
        'last_transaction': int(ts_total['Jumlah_Transaksi'].iloc[-1]) if len(ts_total) > 0 else 0
    })

@app.route('/api/trend')
def get_trend():
    """API untuk data tren aktual vs prediksi"""
    data = load_csv_data()
    ts_total = data.get('ts_total', pd.DataFrame())
    
    horizon = request.args.get('horizon', 'h7')
    days = int(request.args.get('days', 90))
    
    # Data aktual
    recent = ts_total.tail(days) if len(ts_total) > days else ts_total
    
    result = {
        'dates': recent['Tanggal'].dt.strftime('%Y-%m-%d').tolist(),
        'actual': [int(x) for x in recent['Jumlah_Transaksi'].tolist()],
        'predicted': []
    }
    
    # Data prediksi
    pred_data = load_predictions(horizon)
    if pred_data and 'y_pred' in pred_data:
        n = len(result['dates'])
        if hasattr(pred_data['y_pred'], 'tolist'):
            y_pred = pred_data['y_pred'][-n:].tolist()
        else:
            y_pred = list(pred_data['y_pred'][-n:])
        result['predicted'] = [round(float(x), 1) for x in y_pred]
    
    return jsonify(result)

@app.route('/api/top_products')
def get_top_products():
    """API untuk top 10 produk terlaris"""
    data = load_csv_data()
    ts_kode = data.get('ts_kode', pd.DataFrame())
    
    if len(ts_kode) == 0:
        return jsonify({'products': [], 'values': []})
    
    # Agregasi total per produk
    product_cols = [col for col in ts_kode.columns if col != 'Tanggal']
    totals = ts_kode[product_cols].sum().sort_values(ascending=False).head(10)
    
    return jsonify({
        'products': totals.index.tolist(),
        'values': [int(x) for x in totals.values.tolist()]
    })

@app.route('/api/categories')
def get_categories():
    """API untuk distribusi kategori produk"""
    data = load_csv_data()
    ts_kategori = data.get('ts_kategori', pd.DataFrame())
    
    if len(ts_kategori) == 0:
        return jsonify({'categories': [], 'values': []})
    
    # Agregasi total per kategori
    cat_cols = [col for col in ts_kategori.columns if col != 'Tanggal']
    totals = ts_kategori[cat_cols].sum().sort_values(ascending=False)
    
    return jsonify({
        'categories': totals.index.tolist(),
        'values': [int(x) for x in totals.values.tolist()]
    })

@app.route('/api/heatmap')
def get_heatmap():
    """API untuk heatmap aktivitas mingguan"""
    data = load_csv_data()
    ts_total = data.get('ts_total', pd.DataFrame())
    
    if len(ts_total) == 0:
        return jsonify({'days': [], 'values': []})
    
    # Rata-rata transaksi per hari dalam seminggu
    ts_total['DayOfWeek'] = ts_total['Tanggal'].dt.dayofweek
    daily_avg = ts_total.groupby('DayOfWeek')['Jumlah_Transaksi'].mean()
    
    days = ['Senin', 'Selasa', 'Rabu', 'Kamis', 'Jumat', 'Sabtu', 'Minggu']
    values = [round(float(daily_avg.get(i, 0)), 2) for i in range(7)]
    
    return jsonify({
        'days': days,
        'values': values
    })

@app.route('/api/recommendations')
def get_recommendations():
    """API untuk rekomendasi deposit saldo"""
    data = load_csv_data()
    ts_kategori = data.get('ts_kategori', pd.DataFrame())
    
    recommendations = []
    
    if len(ts_kategori) > 0:
        cat_cols = [col for col in ts_kategori.columns if col != 'Tanggal']
        
        # Rata-rata 7 hari terakhir per kategori
        recent = ts_kategori.tail(7)
        
        # Harga rata-rata per kategori (estimasi)
        price_map = {
            'Token PLN': 75000,
            'E-Wallet Dana': 50000,
            'E-Wallet OVO': 50000,
            'E-Wallet GoPay': 50000,
            'E-Wallet ShopeePay': 50000,
            'Pulsa Telkomsel': 25000,
            'Pulsa XL': 20000,
            'Pulsa Indosat': 20000,
            'Pulsa Tri': 15000,
            'Paket Data': 35000
        }
        
        for cat in cat_cols:
            if cat in recent.columns:
                avg_7d = float(recent[cat].mean())
                pred_7d = avg_7d * 7
                price = price_map.get(cat, 30000)
                nominal = pred_7d * price
                
                if nominal > 500000:
                    priority = 'high'
                elif nominal > 200000:
                    priority = 'medium'
                else:
                    priority = 'low'
                
                recommendations.append({
                    'category': cat,
                    'pred_transactions': round(pred_7d, 1),
                    'estimated_nominal': int(round(nominal, 0)),
                    'priority': priority
                })
        
        # Sort by estimated nominal
        recommendations.sort(key=lambda x: x['estimated_nominal'], reverse=True)
    
    return jsonify({'recommendations': recommendations[:10]})

@app.route('/api/zero_days')
def get_zero_days():
    """API untuk analisis hari tanpa transaksi"""
    data = load_csv_data()
    ts_total = data.get('ts_total', pd.DataFrame())
    
    if len(ts_total) == 0:
        return jsonify({'zero_days': 0, 'percentage': 0, 'recent_streak': 0})
    
    zero_days = int((ts_total['Jumlah_Transaksi'] == 0).sum())
    total_days = len(ts_total)
    percentage = round((zero_days / total_days) * 100, 2)
    
    # Hitung streak terbaru
    recent_streak = 0
    for val in ts_total['Jumlah_Transaksi'].iloc[::-1]:
        if val == 0:
            recent_streak += 1
        else:
            break
    
    return jsonify({
        'zero_days': zero_days,
        'total_days': total_days,
        'percentage': percentage,
        'recent_streak': recent_streak
    })

@app.route('/api/model_performance')
def get_model_performance():
    """API untuk performa semua model"""
    metrics = load_model_metrics()
    
    performance = []
    for horizon in ['h1', 'h7', 'h30']:
        h_metrics = metrics.get(horizon, {})
        performance.append({
            'horizon': horizon.upper(),
            'label': f"Horizon {horizon[1:]} Hari",
            'mape': round(float(h_metrics.get('MAPE', 0)), 2),
            'rmse': round(float(h_metrics.get('RMSE', 0)), 2),
            'mae': round(float(h_metrics.get('MAE', 0)), 2)
        })
    
    return jsonify({'performance': performance})

@app.route('/api/filter_data')
def filter_data():
    """API untuk filter data berdasarkan parameter"""
    data = load_csv_data()
    
    category = request.args.get('category', 'all')
    product = request.args.get('product', 'all')
    start_date = request.args.get('start_date')
    end_date = request.args.get('end_date')
    
    if category != 'all' and 'ts_kategori' in data:
        df = data['ts_kategori']
        if category in df.columns:
            filtered = df[['Tanggal', category]].copy()
            filtered.columns = ['Tanggal', 'Jumlah_Transaksi']
        else:
            filtered = data.get('ts_total', pd.DataFrame())
    elif product != 'all' and 'ts_kode' in data:
        df = data['ts_kode']
        if product in df.columns:
            filtered = df[['Tanggal', product]].copy()
            filtered.columns = ['Tanggal', 'Jumlah_Transaksi']
        else:
            filtered = data.get('ts_total', pd.DataFrame())
    else:
        filtered = data.get('ts_total', pd.DataFrame())
    
    if start_date:
        filtered = filtered[filtered['Tanggal'] >= start_date]
    if end_date:
        filtered = filtered[filtered['Tanggal'] <= end_date]
    
    return jsonify({
        'dates': filtered['Tanggal'].dt.strftime('%Y-%m-%d').tolist(),
        'values': [int(x) if not pd.isna(x) else 0 for x in filtered['Jumlah_Transaksi'].tolist()]
    })

@app.route('/api/upload_log', methods=['POST'])
def upload_log():
    """API untuk upload file log JSON dari Telegram"""
    if 'file' not in request.files:
        return jsonify({'success': False, 'message': 'No file uploaded'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'success': False, 'message': 'No file selected'}), 400
    
    if file and file.filename.endswith('.json'):
        try:
            content = json.load(file)
            # Simpan ke folder Log
            log_path = os.path.join(ROOT_DIR, 'Log', f'uploaded_{datetime.now().strftime("%Y%m%d_%H%M%S")}.json')
            with open(log_path, 'w', encoding='utf-8') as f:
                json.dump(content, f, ensure_ascii=False, indent=2)
            
            return jsonify({
                'success': True, 
                'message': f'File berhasil diupload: {file.filename}',
                'records': len(content) if isinstance(content, list) else 1
            })
        except Exception as e:
            return jsonify({'success': False, 'message': str(e)}), 500
    
    return jsonify({'success': False, 'message': 'Invalid file format. Please upload JSON file.'}), 400

# ============================================================
# MAIN
# ============================================================

if __name__ == '__main__':
    print("=" * 60)
    print("Dashboard Prediksi Penjualan - My Fastbiller")
    print("=" * 60)
    print(f"Root Directory: {ROOT_DIR}")
    print("Starting Flask server...")
    print("Access dashboard at: http://127.0.0.1:5000")
    print("=" * 60)
    
    app.run(debug=True, host='0.0.0.0', port=5000)
