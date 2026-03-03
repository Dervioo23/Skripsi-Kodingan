import os
import sys
import json
import logging
import pickle
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from flask import Flask, render_template, jsonify, request

# Add parent directory to path for imports
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, PROJECT_ROOT)

# ============================================================================
# LOGGING
# ============================================================================

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

# ============================================================================
# FLASK APP
# ============================================================================

app = Flask(__name__)

# Paths
DATA_DIR = os.path.join(PROJECT_ROOT, 'data', 'final')
MODEL_DIR = os.path.join(PROJECT_ROOT, 'models')

# ============================================================================
# DATA CACHE (loaded once at startup)
# ============================================================================

_cache = {
    'ts_data': None,
    'lstm_metrics': None,
    'category_data': None,
    'category_nominal': None,
    'loaded': False
}


def _load_all_data():
    """Load all data once into memory cache."""
    if _cache['loaded']:
        return

    logger.info("Loading data into cache...")

    # Time series total
    filepath = os.path.join(DATA_DIR, 'ts_total.csv')
    df = pd.read_csv(filepath, parse_dates=['Tanggal'])
    df['Hari'] = df['Tanggal'].dt.day_name()
    df['Bulan'] = df['Tanggal'].dt.month
    _cache['ts_data'] = df

    # LSTM metrics
    filepath = os.path.join(MODEL_DIR, 'metrics_all_horizons.pkl')
    if os.path.exists(filepath):
        with open(filepath, 'rb') as f:
            _cache['lstm_metrics'] = pickle.load(f)

    # Category data (jumlah transaksi)
    filepath = os.path.join(DATA_DIR, 'ts_per_kategori_jumlah.csv')
    if os.path.exists(filepath):
        _cache['category_data'] = pd.read_csv(filepath, parse_dates=['Tanggal'])

    # Category data (nominal)
    filepath = os.path.join(DATA_DIR, 'ts_per_kategori_nominal.csv')
    if os.path.exists(filepath):
        _cache['category_nominal'] = pd.read_csv(filepath, parse_dates=['Tanggal'])

    _cache['loaded'] = True
    logger.info("Data loaded successfully.")


def get_ts_data():
    _load_all_data()
    return _cache['ts_data']


def get_lstm_metrics():
    _load_all_data()
    return _cache['lstm_metrics']


def get_category_data():
    _load_all_data()
    return _cache['category_data']


def get_category_nominal():
    _load_all_data()
    return _cache['category_nominal']


# ============================================================================
# KPI CALCULATIONS
# ============================================================================

def calculate_kpis(df, lstm_metrics):
    """Calculate KPI metrics for dashboard"""

    recent = df[df['Jumlah_Transaksi'] > 0].tail(60)

    yesterday_actual = recent['Jumlah_Transaksi'].iloc[-1] if len(recent) > 0 else 0
    day_before = recent['Jumlah_Transaksi'].iloc[-2] if len(recent) > 1 else 0

    if day_before > 0:
        daily_trend = ((yesterday_actual - day_before) / day_before) * 100
    else:
        daily_trend = 0

    h1_pred = lstm_metrics[1]['y_pred'][-1] if lstm_metrics and 1 in lstm_metrics else 0
    h7_pred = np.mean(lstm_metrics[7]['y_pred'][-7:]) if lstm_metrics and 7 in lstm_metrics else 0
    h30_pred = np.mean(lstm_metrics[30]['y_pred'][-30:]) if lstm_metrics and 30 in lstm_metrics else 0

    h1_mape = lstm_metrics[1]['mape'] if lstm_metrics and 1 in lstm_metrics else 0
    h7_mape = lstm_metrics[7]['mape'] if lstm_metrics and 7 in lstm_metrics else 0
    h30_mape = lstm_metrics[30]['mape'] if lstm_metrics and 30 in lstm_metrics else 0

    avg_7d = recent['Jumlah_Transaksi'].tail(7).mean() if len(recent) >= 7 else 0

    h1_trend = ((h1_pred - yesterday_actual) / yesterday_actual * 100) if yesterday_actual > 0 else 0
    h7_trend = ((h7_pred - avg_7d) / avg_7d * 100) if avg_7d > 0 else 0

    return {
        'yesterday_actual': int(yesterday_actual),
        'daily_trend': float(round(daily_trend, 1)),
        'h1_prediction': int(h1_pred) if not np.isnan(h1_pred) else 0,
        'h1_trend': float(round(h1_trend, 1)),
        'h7_prediction': int(h7_pred) if not np.isnan(h7_pred) else 0,
        'h7_total': int(h7_pred * 7) if not np.isnan(h7_pred) else 0,
        'h7_trend': float(round(h7_trend, 1)),
        'h30_prediction': int(h30_pred) if not np.isnan(h30_pred) else 0,
        'h30_total': int(h30_pred * 30) if not np.isnan(h30_pred) else 0,
        'h1_mape': float(round(h1_mape, 1)),
        'h7_mape': float(round(h7_mape, 1)),
        'h30_mape': float(round(h30_mape, 1)),
        'avg_accuracy': float(round((100 - (h1_mape + h7_mape + h30_mape) / 3), 1)),
        'avg_7d': int(avg_7d)
    }


# ============================================================================
# PATTERN ANALYSIS
# ============================================================================

def calculate_weekly_pattern(df):
    """Calculate weekly pattern statistics"""
    active = df[df['Jumlah_Transaksi'] > 0].copy()
    day_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    pattern = active.groupby('Hari')['Jumlah_Transaksi'].mean().reindex(day_order)

    return {
        'labels': day_order,
        'values': [float(round(v, 1)) for v in pattern.fillna(0).tolist()]
    }


def calculate_monthly_pattern(df):
    """Calculate monthly pattern statistics"""
    active = df[df['Jumlah_Transaksi'] > 0].copy()
    pattern = active.groupby('Bulan')['Jumlah_Transaksi'].mean()

    months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    values = [pattern.get(i+1, 0) for i in range(12)]

    return {
        'labels': months,
        'values': [float(round(v, 1)) for v in values]
    }


def get_top_categories(cat_df):
    """Get top 5 categories by transaction volume"""
    if cat_df is None:
        return {'labels': [], 'values': []}

    try:
        category_cols = [col for col in cat_df.columns if col != 'Tanggal']
        totals = cat_df[category_cols].sum().sort_values(ascending=False)
        top5 = totals.head(5)

        return {
            'labels': top5.index.tolist(),
            'values': [int(v) for v in top5.values.tolist()]
        }
    except Exception as e:
        logger.error(f"Error in get_top_categories: {e}")
        return {'labels': [], 'values': []}


# ============================================================================
# CATEGORY INTELLIGENCE ENGINE
# ============================================================================

def analyze_category_trends(cat_df, cat_nominal_df, horizon=1):
    """
    Analisis tren per kategori produk untuk menghasilkan rekomendasi spesifik.
    Menggunakan data historis per kategori + distribusi proporsional.
    """
    if cat_df is None:
        return []

    category_cols = [col for col in cat_df.columns if col != 'Tanggal']
    results = []

    for col in category_cols:
        series = cat_df[col].values
        total_txn = float(np.sum(series))
        if total_txn == 0:
            continue

        # Periode analisis berdasarkan horizon
        if horizon == 1:
            recent = series[-7:]    # 7 hari terakhir
            prev = series[-14:-7]   # 7 hari sebelumnya
            label_period = '7 hari terakhir'
        elif horizon == 7:
            recent = series[-14:]   # 14 hari terakhir
            prev = series[-28:-14]  # 14 hari sebelumnya
            label_period = '14 hari terakhir'
        else:
            recent = series[-30:]   # 30 hari terakhir
            prev = series[-60:-30]  # 30 hari sebelumnya
            label_period = '30 hari terakhir'

        recent_mean = float(np.mean(recent)) if len(recent) > 0 else 0
        prev_mean = float(np.mean(prev)) if len(prev) > 0 else 0
        overall_mean = float(np.mean(series))

        # Trend calculation
        if prev_mean > 0:
            trend_pct = ((recent_mean - prev_mean) / prev_mean) * 100
        else:
            trend_pct = 0

        # Zero-day ratio (intermittent demand indicator)
        zero_days = int(np.sum(recent == 0))
        total_recent_days = len(recent)
        zero_ratio = zero_days / total_recent_days if total_recent_days > 0 else 0

        # Volatility (coefficient of variation)
        recent_std = float(np.std(recent))
        cv = (recent_std / recent_mean * 100) if recent_mean > 0 else 0

        # Proporsi terhadap total
        recent_total = float(np.sum(cat_df[category_cols].values[-len(recent):]))
        share_pct = (float(np.sum(recent)) / recent_total * 100) if recent_total > 0 else 0

        # Nominal rata-rata per transaksi
        avg_nominal = 0
        if cat_nominal_df is not None and col in cat_nominal_df.columns:
            nom_recent = cat_nominal_df[col].values[-len(recent):]
            txn_recent = recent
            # Rata-rata nominal per transaksi (hanya hari aktif)
            active_mask = txn_recent > 0
            if np.any(active_mask):
                avg_nominal = float(np.mean(nom_recent[active_mask] / txn_recent[active_mask]))

        # Day-of-week pattern untuk kategori ini
        cat_with_date = cat_df[['Tanggal', col]].copy()
        cat_with_date['DayOfWeek'] = cat_with_date['Tanggal'].dt.dayofweek
        dow_pattern = cat_with_date.groupby('DayOfWeek')[col].mean()
        peak_day_idx = int(dow_pattern.idxmax()) if len(dow_pattern) > 0 else 0
        day_names = ['Senin', 'Selasa', 'Rabu', 'Kamis', 'Jumat', 'Sabtu', 'Minggu']
        peak_day = day_names[peak_day_idx] if peak_day_idx < len(day_names) else 'N/A'

        # Determine status
        if trend_pct > 20:
            status = 'rising'
        elif trend_pct < -20:
            status = 'declining'
        elif zero_ratio > 0.5:
            status = 'intermittent'
        else:
            status = 'stable'

        results.append({
            'category': col,
            'recent_mean': round(recent_mean, 1),
            'prev_mean': round(prev_mean, 1),
            'overall_mean': round(overall_mean, 1),
            'trend_pct': round(trend_pct, 1),
            'zero_ratio': round(zero_ratio, 2),
            'zero_days': zero_days,
            'total_recent_days': total_recent_days,
            'cv': round(cv, 1),
            'share_pct': round(share_pct, 1),
            'avg_nominal': int(avg_nominal),
            'peak_day': peak_day,
            'status': status,
            'label_period': label_period
        })

    # Sort by share_pct descending
    results.sort(key=lambda x: x['share_pct'], reverse=True)
    return results


def generate_category_recommendations(category_analysis, horizon=1):
    """
    Generate rekomendasi bisnis spesifik per kategori berdasarkan analisis tren.
    """
    recommendations = []

    for cat in category_analysis:
        name = cat['category']
        trend = cat['trend_pct']
        status = cat['status']
        share = cat['share_pct']
        zero_ratio = cat['zero_ratio']
        cv = cat['cv']
        peak_day = cat['peak_day']
        avg_nominal = cat['avg_nominal']
        recent_mean = cat['recent_mean']

        # Skip kategori dengan share sangat kecil
        if share < 1.0 and status == 'stable':
            continue

        rec = {
            'category': name,
            'status': status,
            'trend_pct': trend,
            'share_pct': share,
            'priority': 'low',
            'actions': [],
            'insight': ''
        }

        # === PRIORITY SCORING ===
        # High: share > 10% AND (rising/declining significantly)
        # Medium: share > 5% OR notable trend
        # Low: everything else
        if share > 10 and abs(trend) > 15:
            rec['priority'] = 'high'
        elif share > 5 or abs(trend) > 25:
            rec['priority'] = 'medium'

        # === GENERATE INSIGHTS & ACTIONS ===
        if status == 'rising':
            rec['insight'] = f'{name} naik {trend:+.0f}% dengan rata-rata {recent_mean:.0f} transaksi/hari (share {share:.1f}%)'

            if horizon == 1:
                rec['actions'].append(f'Pastikan saldo deposit untuk {name} mencukupi hari ini')
                if avg_nominal > 0:
                    est_deposit = int(recent_mean * avg_nominal * 1.3)
                    rec['actions'].append(f'Estimasi kebutuhan deposit: Rp {est_deposit:,}')
            elif horizon == 7:
                rec['actions'].append(f'Alokasikan budget mingguan lebih untuk {name}')
                rec['actions'].append(f'Hari puncak: {peak_day} - fokuskan promosi di hari ini')
            else:
                rec['actions'].append(f'Pertimbangkan negosiasi harga supplier untuk {name}')
                rec['actions'].append(f'Evaluasi margin keuntungan dan potensi bundling')

        elif status == 'declining':
            rec['insight'] = f'{name} turun {trend:+.0f}% dengan rata-rata {recent_mean:.0f} transaksi/hari (share {share:.1f}%)'

            if horizon == 1:
                rec['actions'].append(f'Kurangi alokasi deposit {name} sementara')
                rec['actions'].append(f'Kirim promo khusus ke pelanggan setia {name}')
            elif horizon == 7:
                rec['actions'].append(f'Jalankan kampanye reaktivasi pelanggan {name}')
                rec['actions'].append(f'Analisis kompetitor untuk harga {name}')
            else:
                rec['actions'].append(f'Review strategi pricing {name}')
                rec['actions'].append(f'Pertimbangkan diversifikasi produk pengganti')

        elif status == 'intermittent':
            rec['insight'] = f'{name} bersifat intermittent ({cat["zero_days"]}/{cat["total_recent_days"]} hari tanpa transaksi)'

            if horizon == 1:
                rec['actions'].append(f'Siapkan stok minimal untuk {name}')
            elif horizon == 7:
                rec['actions'].append(f'Fokus promosi {name} di hari {peak_day} (hari puncak)')
            else:
                rec['actions'].append(f'Evaluasi apakah {name} masih layak dipertahankan')

        else:  # stable
            rec['insight'] = f'{name} stabil di rata-rata {recent_mean:.0f} transaksi/hari (share {share:.1f}%)'

            if share > 10:
                rec['actions'].append(f'Pertahankan stok dan layanan {name}')
                rec['actions'].append(f'Hari puncak: {peak_day}')

        if rec['actions']:
            recommendations.append(rec)

    return recommendations


# ============================================================================
# DECISION ENGINE (Enhanced)
# ============================================================================

def generate_alerts(df, kpis, weekly_pattern):
    """Generate alerts and recommendations"""
    alerts = []
    recommendations = []

    if kpis['h1_trend'] > 15:
        alerts.append({
            'type': 'warning',
            'icon': '📈',
            'message': f"Prediksi lonjakan transaksi besok (+{kpis['h1_trend']:.0f}%)"
        })
    elif kpis['h1_trend'] < -15:
        alerts.append({
            'type': 'info',
            'icon': '📉',
            'message': f"Prediksi penurunan transaksi besok ({kpis['h1_trend']:.0f}%)"
        })

    if kpis['h7_trend'] > 10:
        alerts.append({
            'type': 'success',
            'icon': '🔥',
            'message': f"Tren 7 hari ke depan meningkat (+{kpis['h7_trend']:.0f}% vs rata-rata)"
        })

    weekend_avg = (weekly_pattern['values'][5] + weekly_pattern['values'][6]) / 2
    weekday_avg = sum(weekly_pattern['values'][:5]) / 5
    if weekend_avg > weekday_avg * 1.2:
        alerts.append({
            'type': 'info',
            'icon': '📅',
            'message': f"Weekend konsisten lebih ramai ({((weekend_avg/weekday_avg)-1)*100:.0f}% lebih tinggi)"
        })

    alerts.append({
        'type': 'success',
        'icon': '✅',
        'message': f"Akurasi model: {kpis['avg_accuracy']:.0f}% (MAPE ~{kpis['h1_mape']:.0f}%)"
    })

    if kpis['h7_trend'] > 10:
        recommendations.append({
            'icon': '💰',
            'title': 'Siapkan Saldo',
            'message': 'Prediksi transaksi naik, pastikan saldo mencukupi untuk 7 hari ke depan.'
        })

    if kpis['h1_trend'] > 20:
        recommendations.append({
            'icon': '⚡',
            'title': 'Antisipasi Lonjakan',
            'message': 'Siapkan kapasitas ekstra, potensi lonjakan transaksi tinggi.'
        })

    min_day_idx = weekly_pattern['values'].index(min(weekly_pattern['values']))
    min_day = weekly_pattern['labels'][min_day_idx]
    recommendations.append({
        'icon': '📊',
        'title': 'Hari Sepi',
        'message': f'{min_day} adalah hari paling sepi. Cocok untuk maintenance/promosi.'
    })

    max_day_idx = weekly_pattern['values'].index(max(weekly_pattern['values']))
    max_day = weekly_pattern['labels'][max_day_idx]
    recommendations.append({
        'icon': '🎯',
        'title': 'Hari Ramai',
        'message': f'{max_day} adalah hari tersibuk. Fokuskan promosi di hari ini.'
    })

    return alerts, recommendations


def generate_horizon_decisions(lstm_metrics, kpis, category_analysis, horizon=1):
    """
    Generate horizon-specific decision support dengan kategori intelligence.

    H-1: Keputusan OPERASIONAL (harian) - aksi segera
    H-7: Keputusan TAKTIS (mingguan) - perencanaan jangka pendek
    H-30: Keputusan STRATEGIS (bulanan) - perencanaan jangka menengah
    """
    decisions = {
        'horizon': horizon,
        'horizon_label': '',
        'summary': '',
        'confidence': {},
        'alerts': [],
        'recommendations': [],
        'category_recommendations': [],
        'metrics': {}
    }

    if not lstm_metrics or horizon not in lstm_metrics:
        decisions['summary'] = 'Data prediksi tidak tersedia.'
        return decisions

    m = lstm_metrics[horizon]
    y_pred = m['y_pred']
    y_test = m['y_test']
    mape = m['mape']
    rmse = m.get('rmse', 0)

    pred_mean = float(np.mean(y_pred))
    pred_std = float(np.std(y_pred))
    pred_last = float(y_pred[-1])
    pred_first = float(y_pred[0])
    trend_pct = ((pred_last - pred_first) / pred_first * 100) if pred_first > 0 else 0

    # Confidence scoring
    accuracy = 100 - mape
    if accuracy >= 85:
        confidence_level = 'high'
        confidence_label = 'Tinggi'
        confidence_color = 'success'
    elif accuracy >= 70:
        confidence_level = 'medium'
        confidence_label = 'Sedang'
        confidence_color = 'warning'
    else:
        confidence_level = 'low'
        confidence_label = 'Rendah'
        confidence_color = 'danger'

    decisions['confidence'] = {
        'level': confidence_level,
        'label': confidence_label,
        'color': confidence_color,
        'accuracy': round(accuracy, 1),
        'mape': round(mape, 1)
    }

    decisions['metrics'] = {
        'pred_mean': round(pred_mean, 1),
        'pred_std': round(pred_std, 1),
        'pred_last': round(pred_last, 1),
        'trend_pct': round(trend_pct, 1),
        'mape': round(mape, 1),
        'accuracy': round(accuracy, 1)
    }

    # Category recommendations
    cat_recs = generate_category_recommendations(category_analysis, horizon)
    decisions['category_recommendations'] = cat_recs

    # Count rising/declining categories for summary
    rising_cats = [c for c in category_analysis if c['status'] == 'rising' and c['share_pct'] > 3]
    declining_cats = [c for c in category_analysis if c['status'] == 'declining' and c['share_pct'] > 3]

    # =========================================================================
    # H-1: Keputusan OPERASIONAL (Harian)
    # =========================================================================
    if horizon == 1:
        decisions['horizon_label'] = 'Operasional (Harian)'
        decisions['summary'] = f"Prediksi besok: ~{pred_last:.0f} transaksi (confidence: {confidence_label}, akurasi {accuracy:.0f}%)"

        if pred_last > pred_mean * 1.2:
            decisions['alerts'].append({
                'type': 'warning',
                'icon': '🔥',
                'message': f'Volume TINGGI diprediksi besok (+{((pred_last/pred_mean)-1)*100:.0f}% dari rata-rata)',
                'priority': 'high'
            })
        elif pred_last < pred_mean * 0.8:
            decisions['alerts'].append({
                'type': 'info',
                'icon': '📉',
                'message': f'Volume RENDAH diprediksi besok ({((pred_last/pred_mean)-1)*100:.0f}% dari rata-rata)',
                'priority': 'medium'
            })
        else:
            decisions['alerts'].append({
                'type': 'success',
                'icon': '✅',
                'message': 'Volume transaksi besok diprediksi NORMAL',
                'priority': 'low'
            })

        # Rising categories alert
        if rising_cats:
            top_rising = rising_cats[0]
            decisions['alerts'].append({
                'type': 'warning',
                'icon': '📈',
                'message': f'{top_rising["category"]} sedang naik {top_rising["trend_pct"]:+.0f}% - siapkan deposit ekstra',
                'priority': 'high'
            })

        if declining_cats:
            top_declining = declining_cats[0]
            decisions['alerts'].append({
                'type': 'info',
                'icon': '📉',
                'message': f'{top_declining["category"]} menurun {top_declining["trend_pct"]:+.0f}% - kurangi alokasi',
                'priority': 'medium'
            })

        # Rekomendasi operasional
        if pred_last > pred_mean * 1.2:
            decisions['recommendations'].extend([
                {'icon': '💳', 'title': 'Top Up Saldo', 'message': f'Siapkan saldo minimal Rp {int(pred_last * 15000):,} untuk antisipasi lonjakan.', 'priority': 'high'},
                {'icon': '👁️', 'title': 'Monitor Real-time', 'message': 'Pantau dashboard secara berkala untuk deteksi anomali.', 'priority': 'medium'},
                {'icon': '📞', 'title': 'Siaga CS', 'message': 'Pastikan tim support siap jika ada keluhan pelanggan.', 'priority': 'medium'}
            ])
        elif pred_last < pred_mean * 0.8:
            decisions['recommendations'].extend([
                {'icon': '🔧', 'title': 'Jadwalkan Maintenance', 'message': 'Waktu yang tepat untuk update sistem atau perbaikan.', 'priority': 'low'},
                {'icon': '📢', 'title': 'Push Promosi', 'message': 'Kirim notifikasi promo untuk meningkatkan transaksi.', 'priority': 'medium'}
            ])
        else:
            decisions['recommendations'].extend([
                {'icon': '📊', 'title': 'Operasi Normal', 'message': 'Jalankan operasi seperti biasa dengan monitoring standar.', 'priority': 'low'},
                {'icon': '💡', 'title': 'Evaluasi Harian', 'message': 'Review performa hari ini untuk perbandingan besok.', 'priority': 'low'}
            ])

    # =========================================================================
    # H-7: Keputusan TAKTIS (Mingguan)
    # =========================================================================
    elif horizon == 7:
        decisions['horizon_label'] = 'Taktis (Mingguan)'
        total_pred = pred_mean * 7
        decisions['summary'] = f"Prediksi 7 hari: ~{total_pred:.0f} transaksi (rata-rata {pred_mean:.0f}/hari, confidence: {confidence_label})"

        if trend_pct > 10:
            decisions['alerts'].append({
                'type': 'success',
                'icon': '📈',
                'message': f'Tren mingguan NAIK (+{trend_pct:.0f}%)',
                'priority': 'high'
            })
        elif trend_pct < -10:
            decisions['alerts'].append({
                'type': 'warning',
                'icon': '📉',
                'message': f'Tren mingguan TURUN ({trend_pct:.0f}%)',
                'priority': 'high'
            })
        else:
            decisions['alerts'].append({
                'type': 'info',
                'icon': '➡️',
                'message': 'Tren mingguan STABIL',
                'priority': 'low'
            })

        cv = (pred_std / pred_mean * 100) if pred_mean > 0 else 0
        if cv > 30:
            decisions['alerts'].append({
                'type': 'warning',
                'icon': '⚠️',
                'message': f'Variabilitas tinggi minggu ini (CV={cv:.0f}%)',
                'priority': 'medium'
            })

        # Category intelligence for tactical
        if rising_cats:
            names = ', '.join([c['category'] for c in rising_cats[:3]])
            decisions['alerts'].append({
                'type': 'success',
                'icon': '🚀',
                'message': f'Kategori naik: {names}',
                'priority': 'high'
            })
        if declining_cats:
            names = ', '.join([c['category'] for c in declining_cats[:3]])
            decisions['alerts'].append({
                'type': 'warning',
                'icon': '⚠️',
                'message': f'Kategori turun: {names}',
                'priority': 'medium'
            })

        if trend_pct > 10:
            decisions['recommendations'].extend([
                {'icon': '💰', 'title': 'Tambah Modal Kerja', 'message': f'Siapkan saldo tambahan ~Rp {int(total_pred * 15000 * 0.2):,} untuk antisipasi.', 'priority': 'high'},
                {'icon': '📦', 'title': 'Stock Produk', 'message': 'Pastikan stok voucher dan produk digital mencukupi.', 'priority': 'high'},
                {'icon': '🎯', 'title': 'Maksimalkan Promosi', 'message': 'Manfaatkan momentum untuk push marketing.', 'priority': 'medium'}
            ])
        elif trend_pct < -10:
            decisions['recommendations'].extend([
                {'icon': '🔍', 'title': 'Analisis Penyebab', 'message': 'Investigasi faktor penurunan (kompetitor, harga, dll).', 'priority': 'high'},
                {'icon': '💸', 'title': 'Promo Diskon', 'message': 'Pertimbangkan diskon untuk menarik pelanggan.', 'priority': 'medium'},
                {'icon': '📱', 'title': 'Aktivasi User', 'message': 'Kirim reminder ke pelanggan yang tidak aktif.', 'priority': 'medium'}
            ])
        else:
            decisions['recommendations'].extend([
                {'icon': '📋', 'title': 'Review SOP', 'message': 'Evaluasi standar operasi untuk efisiensi.', 'priority': 'low'},
                {'icon': '🧪', 'title': 'A/B Testing', 'message': 'Waktu tepat untuk uji coba fitur atau promo baru.', 'priority': 'low'}
            ])

    # =========================================================================
    # H-30: Keputusan STRATEGIS (Bulanan)
    # =========================================================================
    elif horizon == 30:
        decisions['horizon_label'] = 'Strategis (Bulanan)'
        total_pred = pred_mean * 30
        decisions['summary'] = f"Proyeksi 30 hari: ~{total_pred:.0f} transaksi (revenue ~Rp {int(total_pred * 15000):,}, confidence: {confidence_label})"

        if trend_pct > 15:
            decisions['alerts'].append({
                'type': 'success',
                'icon': '🚀',
                'message': f'Pertumbuhan bulanan KUAT (+{trend_pct:.0f}%)',
                'priority': 'high'
            })
        elif trend_pct < -15:
            decisions['alerts'].append({
                'type': 'warning',
                'icon': '⚠️',
                'message': f'Penurunan bulanan SIGNIFIKAN ({trend_pct:.0f}%)',
                'priority': 'high'
            })
        else:
            decisions['alerts'].append({
                'type': 'info',
                'icon': '📊',
                'message': 'Performa bulanan KONSISTEN',
                'priority': 'low'
            })

        if mape > 20:
            decisions['alerts'].append({
                'type': 'warning',
                'icon': '🎯',
                'message': f'Akurasi prediksi H-30 perlu perhatian (MAPE={mape:.0f}%)',
                'priority': 'medium'
            })

        # Strategic category insights
        high_share = [c for c in category_analysis if c['share_pct'] > 10]
        if high_share:
            for c in high_share[:3]:
                if c['status'] == 'declining':
                    decisions['alerts'].append({
                        'type': 'warning',
                        'icon': '⚠️',
                        'message': f'{c["category"]} (share {c["share_pct"]:.0f}%) menunjukkan tren penurunan - perlu strategi baru',
                        'priority': 'high'
                    })

        if trend_pct > 15:
            decisions['recommendations'].extend([
                {'icon': '📈', 'title': 'Ekspansi Bisnis', 'message': 'Pertimbangkan penambahan produk atau layanan baru.', 'priority': 'high'},
                {'icon': '👥', 'title': 'Rekrut Tim', 'message': 'Evaluasi kebutuhan SDM untuk menangani pertumbuhan.', 'priority': 'medium'},
                {'icon': '🏦', 'title': 'Negosiasi Supplier', 'message': 'Manfaatkan volume untuk negosiasi harga lebih baik.', 'priority': 'high'},
                {'icon': '💼', 'title': 'Investasi Infrastruktur', 'message': 'Tingkatkan kapasitas sistem untuk skalabilitas.', 'priority': 'medium'}
            ])
        elif trend_pct < -15:
            decisions['recommendations'].extend([
                {'icon': '🔬', 'title': 'Riset Pasar', 'message': 'Lakukan survei untuk memahami perubahan perilaku pelanggan.', 'priority': 'high'},
                {'icon': '💡', 'title': 'Inovasi Produk', 'message': 'Kembangkan produk/fitur baru untuk menarik pelanggan.', 'priority': 'high'},
                {'icon': '🤝', 'title': 'Partnership', 'message': 'Jajaki kerjasama strategis untuk memperluas jangkauan.', 'priority': 'medium'},
                {'icon': '💰', 'title': 'Efisiensi Biaya', 'message': 'Review pengeluaran dan optimalkan operasional.', 'priority': 'medium'}
            ])
        else:
            decisions['recommendations'].extend([
                {'icon': '📊', 'title': 'Benchmarking', 'message': 'Bandingkan performa dengan kompetitor.', 'priority': 'low'},
                {'icon': '🎯', 'title': 'Target Setting', 'message': 'Tetapkan target pertumbuhan 5-10% untuk bulan depan.', 'priority': 'medium'},
                {'icon': '📝', 'title': 'Review Strategi', 'message': 'Evaluasi dan sesuaikan strategi bisnis jangka menengah.', 'priority': 'low'}
            ])

    return decisions


# ============================================================================
# CHART DATA
# ============================================================================

def get_forecast_chart_data(df, lstm_metrics, horizon=1):
    """
    Get data for forecast vs actual chart.
    Supports aggregation for H-7 (Weekly) and H-30 (Monthly).
    """
    # 1. Fallback if no metrics
    if not lstm_metrics or horizon not in lstm_metrics:
        display_days = 60
        recent = df.tail(display_days).copy()
        dates = recent['Tanggal'].dt.strftime('%d %b %Y').tolist()
        actual = recent['Jumlah_Transaksi'].tolist()
        return {
            'labels': dates,
            'actual': actual,
            'predicted': [None] * len(dates),
            'horizon': horizon,
            'title': 'Historical Data (No Predictions)'
        }

    # 2. Get data from metrics
    y_pred = lstm_metrics[horizon]['y_pred']
    y_test = lstm_metrics[horizon]['y_test']

    # 3. Match dates
    total_rows = len(df)
    test_start_idx = total_rows - len(y_test)
    dates = df['Tanggal'].iloc[test_start_idx:test_start_idx + len(y_test)].values

    # 4. Create DataFrame for resampling
    chart_df = pd.DataFrame({
        'Tanggal': dates,
        'Actual': y_test,
        'Predicted': y_pred
    })
    chart_df['Tanggal'] = pd.to_datetime(chart_df['Tanggal'])
    chart_df.set_index('Tanggal', inplace=True)

    # 5. Horizon-specific processing
    if horizon == 7:
        # Weekly Aggregation (Sum)
        agg_df = chart_df.resample('W-MON').sum()
        agg_df = agg_df.tail(12)  # Last 12 weeks
        
        labels = []
        for date in agg_df.index:
            start_date = date - timedelta(days=6)
            labels.append(f"{start_date.strftime('%d %b')} - {date.strftime('%d %b %Y')}")
            
        return {
            'labels': labels,
            'actual': [int(x) for x in agg_df['Actual'].tolist()],
            'predicted': [int(x) for x in agg_df['Predicted'].tolist()],
            'horizon': horizon,
            'title': 'Forecast Mingguan (Total Transaksi/Minggu)'
        }

    elif horizon == 30:
        # Monthly Aggregation (Sum)
        agg_df = chart_df.resample('M').sum()
        agg_df = agg_df.tail(12)  # Last 12 months
        
        labels = agg_df.index.strftime('%B %Y').tolist()
        
        return {
            'labels': labels,
            'actual': [int(x) for x in agg_df['Actual'].tolist()],
            'predicted': [int(x) for x in agg_df['Predicted'].tolist()],
            'horizon': horizon,
            'title': 'Forecast Bulanan (Total Transaksi/Bulan)'
        }

    else:
        # Daily (Default H-1)
        display_days = 60
        chart_df = chart_df.tail(display_days)
        
        labels = chart_df.index.strftime('%d %b %Y').tolist()
        
        return {
            'labels': labels,
            'actual': [int(x) for x in chart_df['Actual'].tolist()],
            'predicted': [int(x) for x in chart_df['Predicted'].tolist()],
            'horizon': horizon,
            'title': 'Forecast Harian (H-1)'
        }


def get_heatmap_data(df):
    """Get calendar heatmap data."""
    df_copy = df.copy()
    df_copy['DayOfWeek'] = df_copy['Tanggal'].dt.dayofweek

    recent = df_copy.tail(84).reset_index(drop=True)
    first_dow = recent['DayOfWeek'].iloc[0]

    heatmap = []
    for i in range(first_dow):
        heatmap.append({'date': '', 'value': -1, 'day': i, 'week': 0})

    for _, row in recent.iterrows():
        heatmap.append({
            'date': row['Tanggal'].strftime('%Y-%m-%d'),
            'value': int(row['Jumlah_Transaksi']),
            'day': int(row['DayOfWeek']),
            'week': 0
        })

    remainder = len(heatmap) % 7
    if remainder != 0:
        for i in range(7 - remainder):
            heatmap.append({'date': '', 'value': -1, 'day': 0, 'week': 0})

    return heatmap


# ============================================================================
# ROUTES
# ============================================================================

@app.route('/')
def index():
    """Main dashboard page"""
    return render_template('index.html')


# Custom JSON Encoder for NumPy types
class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.bool_):
            return bool(obj)
        return super(NpEncoder, self).default(obj)

@app.route('/api/dashboard-data')
def dashboard_data():
    """API endpoint for all dashboard data"""
    try:
        df = get_ts_data()
        lstm_metrics = get_lstm_metrics()
        cat_df = get_category_data()

        kpis = calculate_kpis(df, lstm_metrics)
        weekly_pattern = calculate_weekly_pattern(df)
        monthly_pattern = calculate_monthly_pattern(df)
        top_categories = get_top_categories(cat_df)
        alerts, recommendations = generate_alerts(df, kpis, weekly_pattern)
        forecast_chart = get_forecast_chart_data(df, lstm_metrics, horizon=1)
        heatmap = get_heatmap_data(df)

        data = {
            'kpis': kpis,
            'weekly_pattern': weekly_pattern,
            'monthly_pattern': monthly_pattern,
            'top_categories': top_categories,
            'alerts': alerts,
            'recommendations': recommendations,
            'forecast_chart': forecast_chart,
            'heatmap': heatmap,
            'last_updated': datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        }

        return app.response_class(
            response=json.dumps(data, cls=NpEncoder),
            status=200,
            mimetype='application/json'
        )

    except Exception as e:
        import traceback
        error_msg = traceback.format_exc()
        logger.error(f"Error in /api/dashboard-data: {error_msg}")
        return jsonify({
            'error': str(e),
            'traceback': error_msg
        }), 500


@app.route('/api/forecast/<int:horizon>')
def forecast_by_horizon(horizon):
    """API endpoint for forecast data by horizon"""
    df = get_ts_data()
    lstm_metrics = get_lstm_metrics()

    if horizon not in [1, 7, 30]:
        horizon = 1

    chart_data = get_forecast_chart_data(df, lstm_metrics, horizon=horizon)

    return app.response_class(
        response=json.dumps(chart_data, cls=NpEncoder),
        status=200,
        mimetype='application/json'
    )


@app.route('/api/decisions/<int:horizon>')
def decisions_by_horizon(horizon):
    """API endpoint for horizon-specific decision support with category intelligence"""

    if horizon not in [1, 7, 30]:
        horizon = 1

    lstm_metrics = get_lstm_metrics()
    df = get_ts_data()
    cat_df = get_category_data()
    cat_nominal_df = get_category_nominal()
    kpis = calculate_kpis(df, lstm_metrics)

    # Category analysis
    category_analysis = analyze_category_trends(cat_df, cat_nominal_df, horizon=horizon)

    decisions = generate_horizon_decisions(lstm_metrics, kpis, category_analysis, horizon=horizon)

    return app.response_class(
        response=json.dumps(decisions, cls=NpEncoder),
        status=200,
        mimetype='application/json'
    )


@app.route('/api/category-analysis/<int:horizon>')
def category_analysis_endpoint(horizon):
    """API endpoint for detailed category analysis"""

    if horizon not in [1, 7, 30]:
        horizon = 1

    cat_df = get_category_data()
    cat_nominal_df = get_category_nominal()
    category_analysis = analyze_category_trends(cat_df, cat_nominal_df, horizon=horizon)

    return app.response_class(
        response=json.dumps(category_analysis, cls=NpEncoder),
        status=200,
        mimetype='application/json'
    )


# ============================================================================
# MAIN
# ============================================================================

if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("FASTBILLER FORECASTING DASHBOARD - DSS")
    print("=" * 60)
    print(f"Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"URL: http://localhost:5000")
    print("=" * 60 + "\n")

    # Pre-load data into cache
    _load_all_data()

    app.run(debug=False, host='127.0.0.1', port=5000)
