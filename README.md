# Stock Price Prediction & Time Series Analysis 📈

A robust machine learning application for analyzing and forecasting stock prices using **Autoregressive (AR)** and **Moving Average (MA)** models. This project demonstrates a complete workflow from accessing live financial data to statistical validation and future prediction.

## 🚀 Features

-   **Live Data Integration**: Fetches real-time stock data using `yfinance`.
-   **Interactive EDA**: Visualizes time series data with Plotly.
-   **Statistical Tests**: Automated **Augmented Dickey-Fuller (ADF)** test for stationarity checks.
-   **Smart Modeling**: Custom implementations of AR, MA, and ARMA models.
-   **Diagnostics**: Interactive **ACF & PACF** plots for parameter selection.
-   **Professional Report Generation**: Includes a script to generate a detailed PDF report with standard metrics (AIC, BIC, RMSE).
-   **Modern UI**: Built with Streamlit, featuring a dark-themed, responsive design.

## 🛠️ Tech Stack

-   **Python 3.8+**
-   **Streamlit**: for the web interface.
-   **Statsmodels**: for statistical modeling (ARIMA/ADF).
-   **Plotly**: for interactive visualizations.
-   **Pandas & NumPy**: for data manipulation.
-   **Fpdf**: for PDF report generation.

## 📦 Installation

1.  Clone the repository:
    ```bash
    git clone https://github.com/Mugunthan-127/Stock_Price_Prediction-NLP-TIME_SERIES.git
    cd Stock_Price_Prediction-NLP-TIME_SERIES
    ```

2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    ```

## 🏃 Usage

### Run the Web App
Launch the Streamlit dashboard:
```bash
streamlit run app.py
```

### Generate Project Report
Create a professional PDF report with analysis plots:
```bash
python generate_report.py
```

## 📊 Methodology

1.  **Stationarity Check**: We verify if the time series has a constant mean and variance using the ADF test.
2.  **Differencing**: If non-stationary ($p > 0.05$), we apply first-order differencing.
3.  **Parameter Selection**: We use **ACF** (for MA terms) and **PACF** (for AR terms) plots to identify optimal lag values.
4.  **Model Fitting**: We train the selected AR/MA model and evaluate using AIC/BIC.
5.  **Forecasting**: We predict future values based on the trained coefficients.

## 📂 Project Structure

```
├── src/
│   ├── data_loader.py    # Data fetching and stationarity checks
│   ├── visualization.py  # Plotly and Matplotlib plotting functions
│   ├── models.py         # AR/MA model training logic
│   └── evaluation.py     # Metrics calculation
├── app.py                # Main Streamlit application
├── generate_report.py    # PDF Report generator
├── requirements.txt      # Project dependencies
└── README.md             # Project documentation
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## 📜 License

This project is open-source and available under the simple [MIT License](LICENSE).
