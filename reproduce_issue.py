
import pandas as pd
import numpy as np
from src.models import train_model, predict_future
from src.data_loader import generate_synthetic_data, make_stationary

def test_forecasting_logic():
    # 1. Generate Data
    start_date = "2023-01-01"
    end_date = "2023-02-01"
    original_data = generate_synthetic_data(start_date, end_date)
    
    print(f"Original Data Last Value: {original_data.iloc[-1]:.4f}")
    
    # 2. Difference Data (Simulating the App's "Make Stationary" checkbox)
    differenced_data = make_stationary(original_data)
    
    # 3. Train Model on Differenced Data
    # AR(1) on differenced data
    order = (1, 0, 0) 
    model_fit = train_model(differenced_data, order)
    
    if model_fit is None:
        print("Model training failed.")
        return

    # 4. Forecast
    forecast = predict_future(model_fit, steps=5)
    
    print("\nForecasted Values (Raw Output):")
    print(forecast)
    
    # 5. Check Scale
    # If the forecast is around 0 (the scale of differences), but original price is ~150, 
    # then the user sees "wrong" output.
    mean_forecast = forecast.mean()
    print(f"\nMean Forecast: {mean_forecast:.4f}")
    
    if abs(mean_forecast) < 10 and original_data.iloc[-1] > 100:
        print("\nISSUE CONFIRMED: Model is forecasting differences, not actual prices.")
    else:
        print("\nIssue not observed or data scale is ambiguous.")

if __name__ == "__main__":
    test_forecasting_logic()
