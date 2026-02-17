import yfinance as yf
import pandas as pd
from statsmodels.tsa.stattools import adfuller

import numpy as np

def generate_synthetic_data(start_date, end_date):
    """
    Generates synthetic stock price data (Random Walk).
    """
    dates = pd.date_range(start=start_date, end=end_date, freq='B') # Business days
    n = len(dates)
    if n == 0:
        return None
    
    # Random walk
    np.random.seed(42)
    steps = np.random.normal(loc=0.001, scale=0.02, size=n)
    steps[0] = 0
    price_path = 150 * np.exp(np.cumsum(steps))
    
    return pd.Series(data=price_path, index=dates, name="Synthetic Close")

def fetch_stock_data(ticker, start_date, end_date):
    """
    Fetches historical stock data for a given ticker.
    Falls back to synthetic data if fetch fails.
    """
    try:
        data = yf.download(ticker, start=start_date, end=end_date, progress=False)
        
        # Check if data is empty or None
        if data is None or data.empty:
            print(f"yfinance returned no data for {ticker}. Using synthetic data.")
            return generate_synthetic_data(start_date, end_date), True # Data, is_synthetic used flag
            
        # Use 'Adj Close' if available, else 'Close'
        if 'Adj Close' in data.columns:
            series = data['Adj Close']
        else:
            series = data['Close']
        
        # Ensure it's a Series
        if isinstance(series, pd.DataFrame):
             # Handle multi-index columns if present (common in recent yfinance)
            if isinstance(series.columns, pd.MultiIndex):
                # If ticker is in columns, select it
                if ticker in series.columns:
                    series = series[ticker]
                else: 
                     # Just take the first column
                    series = series.iloc[:, 0]
            
            series = series.squeeze()
            
        return series.dropna(), False # Data, is_synthetic=False

    except Exception as e:
        print(f"Error fetching data: {e}. Using synthetic data.")
        return generate_synthetic_data(start_date, end_date), True

def check_stationarity(timeseries):
    """
    Performs Augmented Dickey-Fuller test to check for stationarity.
    Returns a dictionary with test results.
    """
    if timeseries is None or len(timeseries) < 2:
        return {"p_value": 1.0, "is_stationary": False, "error": "Insufficient data"}
        
    result = adfuller(timeseries.dropna())
    return {
        "Test Statistic": result[0],
        "p-value": result[1],
        "Lags Used": result[2],
        "Number of Observations": result[3],
        "is_stationary": result[1] < 0.05
    }

def make_stationary(timeseries):
    """
    Returns the differenced series to make it stationary.
    """
    return timeseries.diff().dropna()
