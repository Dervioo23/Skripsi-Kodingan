"""
Test script to debug API data loading
"""
import os
import sys
import pickle
import numpy as np
import pandas as pd

# Paths
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(PROJECT_ROOT, 'data', 'final')
MODEL_DIR = os.path.join(PROJECT_ROOT, 'models')

print(f"PROJECT_ROOT: {PROJECT_ROOT}")
print(f"DATA_DIR: {DATA_DIR}")
print(f"MODEL_DIR: {MODEL_DIR}")

# Test 1: Load time series
print("\n[TEST 1] Loading time series...")
try:
    filepath = os.path.join(DATA_DIR, 'ts_total.csv')
    print(f"  File exists: {os.path.exists(filepath)}")
    df = pd.read_csv(filepath, parse_dates=['Tanggal'])
    print(f"  Loaded {len(df)} rows")
    print(f"  Columns: {df.columns.tolist()}")
except Exception as e:
    print(f"  ERROR: {e}")

# Test 2: Load LSTM metrics
print("\n[TEST 2] Loading LSTM metrics...")
try:
    filepath = os.path.join(MODEL_DIR, 'metrics_all_horizons.pkl')
    print(f"  File exists: {os.path.exists(filepath)}")
    with open(filepath, 'rb') as f:
        metrics = pickle.load(f)
    print(f"  Horizons: {list(metrics.keys())}")
    for h in metrics.keys():
        print(f"    H-{h}: keys={list(metrics[h].keys())}")
except Exception as e:
    print(f"  ERROR: {e}")

# Test 3: Check category data
print("\n[TEST 3] Checking category data...")
try:
    filepath = os.path.join(DATA_DIR, 'ts_per_kategori_jumlah.csv')
    print(f"  File exists: {os.path.exists(filepath)}")
    if os.path.exists(filepath):
        cat_df = pd.read_csv(filepath)
        print(f"  Loaded {len(cat_df)} rows")
        print(f"  Columns: {cat_df.columns.tolist()}")
except Exception as e:
    print(f"  ERROR: {e}")

print("\n[TESTS COMPLETE]")
