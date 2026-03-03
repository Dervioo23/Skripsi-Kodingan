"""
Debug script for app.py functions
"""
import sys
import os
import pandas as pd
import numpy as np

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app import (
    get_ts_data, 
    get_lstm_metrics, 
    get_category_data,
    calculate_kpis,
    calculate_weekly_pattern,
    calculate_monthly_pattern,
    get_top_categories,
    generate_alerts,
    get_forecast_chart_data,
    get_heatmap_data
)

print("=== STARTING DEBUG ===")

try:
    print("\n1. Loading Data...")
    df = get_ts_data()
    print(f"   DF Shape: {df.shape}")
    
    lstm_metrics = get_lstm_metrics()
    print(f"   LSTM Metrics Keys: {list(lstm_metrics.keys())}")
    
    cat_df = get_category_data()
    print(f"   Category DF Shape: {cat_df.shape}")
    
    print("\n2. Testing KPI Calculation...")
    kpis = calculate_kpis(df, lstm_metrics)
    print("   KPIs calculated successfully")
    print(f"   KPIs: {kpis}")

    print("\n3. Testing Weekly Pattern...")
    weekly = calculate_weekly_pattern(df)
    print("   Weekly pattern calculated successfully")
    
    print("\n4. Testing Monthly Pattern...")
    monthly = calculate_monthly_pattern(df)
    print("   Monthly pattern calculated successfully")
    
    print("\n5. Testing Top Categories...")
    top_cat = get_top_categories(cat_df)
    print(f"   Top Categories: {top_cat}")
    
    print("\n6. Testing Alerts...")
    alerts, recs = generate_alerts(df, kpis, weekly)
    print(f"   Alerts: {len(alerts)}, Recommendations: {len(recs)}")
    
    print("\n7. Testing Forecast Chart...")
    chart = get_forecast_chart_data(df, lstm_metrics)
    print(f"   Chart data points: {len(chart['labels'])}")
    
    print("\n   Testing H-7 Aggregation...")
    chart_h7 = get_forecast_chart_data(df, lstm_metrics, horizon=7)
    print(f"   H-7 Data Points: {len(chart_h7['labels'])}")
    print(f"   H-7 Labels Example: {chart_h7['labels'][-3:]}")

    print("\n   Testing H-30 Aggregation...")
    chart_h30 = get_forecast_chart_data(df, lstm_metrics, horizon=30)
    print(f"   H-30 Data Points: {len(chart_h30['labels'])}")
    print(f"   H-30 Labels Example: {chart_h30['labels'][-3:]}")
    
    print("\n8. Testing Heatmap...")
    heatmap = get_heatmap_data(df)
    print(f"   Heatmap points: {len(heatmap)}")
    
    print("\n=== SUCCESS: ALL FUNCTIONS WORK ===")
    
except Exception as e:
    print(f"\n!!! ERROR ENCOUNTERED !!!")
    print(f"Error: {str(e)}")
    import traceback
    traceback.print_exc()
