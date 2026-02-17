import sys
import os
import pandas as pd
# Add src to path
sys.path.append(os.path.join(os.getcwd(), 'src'))

from src.data_loader import fetch_stock_data, check_stationarity
from src.models import train_model, predict_future

def test_pipeline():
    print("--- Starting Verification ---")
    
    # 1. Test Data Fetching
    print("1. Testing Data Fetching (AAPL)...")
    data, is_synthetic = fetch_stock_data("AAPL", "2023-01-01", "2023-06-01")
    if data is not None and not data.empty:
        print(f"   Success: Fetched {len(data)} records.")
        print(f"   Source: {'Synthetic' if is_synthetic else 'Live'}")
    else:
        print("   Failed: No data fetched.")
        return

    # 2. Test Stationarity
    print("\n2. Testing Stationarity Check...")
    adf_res = check_stationarity(data)
    print(f"   ADF Statistic: {adf_res['Test Statistic']:.4f}")
    print(f"   p-value: {adf_res['p-value']:.4f}")

    # 3. Test Model Training (AR)
    print("\n3. Testing AR(1) Model Training...")
    # Use differenced data to ensure it works ideally, or just raw
    model_fit = train_model(data, order=(1,0,0))
    if model_fit:
        print("   Success: AR(1) Model Trained.")
        print(f"   AIC: {model_fit.aic:.2f}")
    else:
        print("   Failed: Model training error.")
        return

    # 4. Test Forecasting
    print("\n4. Testing Forecasting...")
    forecast = predict_future(model_fit, steps=5)
    if forecast is not None:
        print("   Success: Forecast generated.")
        print(forecast)
    else:
        print("   Failed: Forecasting error.")

    print("\n--- Verification Complete ---")

if __name__ == "__main__":
    test_pipeline()
