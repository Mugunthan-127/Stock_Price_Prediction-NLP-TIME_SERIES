import requests
import yfinance as yf
import sys

print(f"Python version: {sys.version}")
print(f"yfinance version: {yf.__version__}")

print("\n--- Checking Internet Connectivity ---")
try:
    response = requests.get("https://www.google.com", timeout=5)
    print(f"Google Reachable: {response.status_code}")
except Exception as e:
    print(f"Google Unreachable: {e}")

try:
    response = requests.get("https://query1.finance.yahoo.com/v7/finance/chart/AAPL", timeout=5)
    print(f"Yahoo Finance Reachable: {response.status_code}")
except Exception as e:
    print(f"Yahoo Finance Unreachable: {e}")
