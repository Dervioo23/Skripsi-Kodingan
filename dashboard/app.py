from flask import Flask, render_template, jsonify, request, send_from_directory
import pandas as pd
import numpy as np
import os
import json
from datetime import datetime, timedelta

app = Flask(__name__)

# Mock Data & Paths
DATA_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'final')
MODEL_PATH = os.path.join(os.path.dirname(__file__), '..', 'models')

def get_kpi_data():
    # Estimasi dari model H-1
    return {
        "total_prediksi_besok": 45,
        "mape_h7": "15.11%",
        "status_stok": "Aman",
        "avg_daily_sales": 37.27
    }

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/kpi')
def kpi():
    return jsonify(get_kpi_data())

@app.route('/api/charts/trends')
def trends():
    # Mock trend data
    dates = [(datetime.now() - timedelta(days=i)).strftime('%Y-%m-%d') for i in range(30, 0, -1)]
    actual = np.random.randint(30, 50, size=30).tolist()
    prediction = [a + np.random.randint(-5, 5) for a in actual]
    return jsonify({
        "labels": dates,
        "actual": actual,
        "prediction": prediction
    })

@app.route('/api/charts/top-products')
def top_products():
    return jsonify({
        "labels": ["PLN20", "DN50", "DN100", "SP50", "TL10"],
        "values": [120, 95, 80, 60, 45]
    })

@app.route('/api/charts/weekly-pattern')
def weekly_pattern():
    return jsonify({
        "labels": ["Sen", "Sel", "Rab", "Kam", "Jum", "Sab", "Min"],
        "values": [35, 32, 38, 36, 40, 42, 45]
    })

@app.route('/api/charts/categories')
def categories():
    return jsonify({
        "labels": ["E-Wallet", "Token PLN", "Pulsa", "Lainnya"],
        "values": [45, 30, 15, 10]
    })

@app.route('/api/insights')
def insights():
    return jsonify({
        "recommendations": [
            {"item": "Token PLN", "msg": "Prediksi permintaan 7 hari: Rp 2.000.000. Segera deposit."},
            {"item": "E-Wallet Dana", "msg": "Volume meningkat 20% di akhir pekan."}
        ],
        "alerts": [
            "Pola sepi terdeteksi (2 hari berturut-turut). Pertimbangkan promosi."
        ]
    })

@app.route('/api/upload', methods=['POST'])
def upload_log():
    if 'file' not in request.files:
        return jsonify({"error": "No file part"}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({"error": "No selected file"}), 400
    # Process file...
    return jsonify({"success": True, "message": f"File {file.filename} berhasil diunggah dan model sedang diupdate."})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
