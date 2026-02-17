import sys
import os
sys.path.append(os.getcwd())

from src.data_loader import fetch_stock_data
from datetime import date

print("Fetching data for AAPL...")
data, is_synthetic = fetch_stock_data("AAPL", date(2023, 1, 1), date.today())

print(f"Is Synthetic: {is_synthetic}")
print("Data head:")
if data is not None:
    print(data.head())
else:
    print("Data is None")
