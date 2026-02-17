import yfinance as yf
import pandas as pd

print(f"yfinance version: {yf.__version__}")

ticker = "AAPL"
start = "2023-01-01"
end = "2023-06-01"

print(f"Attempting to fetch history for {ticker}...")

try:
    dat = yf.Ticker(ticker)
    hist = dat.history(start=start, end=end)
    
    print("History call complete.")
    print(f"Data shape: {hist.shape}")
    print(hist.head())
    
    if hist.empty:
        print("History is empty!")
    else:
        print("Columns:", hist.columns)

except Exception as e:
    print(f"An error occurred: {e}")
