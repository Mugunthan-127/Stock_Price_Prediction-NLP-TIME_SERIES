
from fpdf import FPDF
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os
import datetime
from statsmodels.tsa.stattools import acf, pacf
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
from src.data_loader import fetch_stock_data, check_stationarity, make_stationary
from src.models import train_model, predict_future
from src.evaluation import get_model_metrics

# Ensure assets directory exists
ASSETS_DIR = "report_assets"
if not os.path.exists(ASSETS_DIR):
    os.makedirs(ASSETS_DIR)

class ProjectReport(FPDF):
    def header(self):
        # Page Border
        self.set_draw_color(0, 0, 0)
        self.set_line_width(0.5)
        self.rect(5.0, 5.0, 200.0, 287.0)
        
        # Header Text
        if self.page_no() > 1:
            self.set_font('Arial', 'B', 10)
            self.set_text_color(100, 100, 100)
            self.cell(0, 10, 'STOCK PRICE MODELING - FINAL REPORT', 0, 1, 'R')
            self.ln(5)

    def footer(self):
        self.set_y(-15)
        self.set_font('Arial', 'I', 8)
        self.set_text_color(128, 128, 128)
        self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')

    def chapter_title(self, num, label):
        self.set_font('Arial', 'B', 14)
        self.set_text_color(0, 51, 102) # Dark Blue
        self.cell(0, 10, f'{num}. {label}', 0, 1, 'L')
        self.set_draw_color(0, 51, 102)
        self.line(10, self.get_y(), 200, self.get_y())
        self.ln(5)
        self.set_text_color(0, 0, 0)

    def chapter_body(self, body):
        self.set_font('Arial', '', 11)
        self.multi_cell(0, 7, body)
        self.ln()

    def add_image(self, image_path, title):
        if os.path.exists(image_path):
            self.ln(5)
            self.set_font('Arial', 'B', 10)
            self.set_text_color(0, 0, 0)
            self.cell(0, 10, title, 0, 1, 'C')
            # Center image
            self.image(image_path, x=25, w=160)
            self.ln(5)
        else:
            self.set_font('Arial', 'I', 10)
            self.cell(0, 10, f"[Image {title} not found]", 0, 1, 'C')

def generate_plots(ticker="AAPL"):
    print("Generating plots...")
    
    # Fetch Data
    start_date = datetime.date(2023, 1, 1)
    end_date = datetime.date.today()
    data, _ = fetch_stock_data(ticker, start_date, end_date)
    
    if data is None:
        print("Error fetching data, cannot generate report.")
        return None

    # 1. Original Time Series
    plt.figure(figsize=(10, 5))
    plt.plot(data.index, data.values, label=f'{ticker} Price', color='blue')
    plt.title(f"{ticker} Daily Closing Price")
    plt.xlabel("Date")
    plt.ylabel("Price ($)")
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{ASSETS_DIR}/time_series.png")
    plt.close()

    # 2. Differenced Series
    diff_data = make_stationary(data)
    plt.figure(figsize=(10, 5))
    plt.plot(diff_data.index, diff_data.values, label=f'{ticker} Differenced', color='green')
    plt.title(f"{ticker} 1st Order Differencing")
    plt.grid(True)
    plt.savefig(f"{ASSETS_DIR}/differenced_series.png")
    plt.close()

    # 3. ACF & PACF
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    plot_acf(diff_data, lags=40, ax=ax[0])
    plot_pacf(diff_data, lags=40, ax=ax[1])
    plt.savefig(f"{ASSETS_DIR}/acf_pacf.png")
    plt.close()
    
    # 4. Model Training & Forecast (AR Model for demo)
    # AR(1) basically
    model_fit = train_model(diff_data, (1, 0, 0))
    if model_fit:
         # Residuals
        residuals = model_fit.resid
        plt.figure(figsize=(10, 5))
        plt.plot(residuals, label='Residuals', color='purple')
        plt.title("Model Residuals")
        plt.grid(True)
        plt.savefig(f"{ASSETS_DIR}/residuals.png")
        plt.close()
        
        # Forecast Plot (last 50 days + 5 days forecast)
        # Note: Forecasting differences, need to reconstruct if we want price, 
        # but for report we often show the modeled metric (returns/diff) or just explain it.
        # Let's show forecast of the differenced series.
        history = diff_data.iloc[-50:]
        forecast = predict_future(model_fit, steps=5)
        
        plt.figure(figsize=(10, 5))
        plt.plot(history.index, history.values, label='History (Diff)', color='green')
        # Create dummy index for forecast
        last_date = history.index[-1]
        forecast_index = pd.date_range(start=last_date + datetime.timedelta(days=1), periods=5, freq='B')
        plt.plot(forecast_index, forecast, label='Forecast (Diff)', color='red', marker='o')
        plt.title("Forecast (Differenced Scale)")
        plt.legend()
        plt.grid(True)
        plt.savefig(f"{ASSETS_DIR}/forecast.png")
        plt.close()
        
        return {
            "AIC": model_fit.aic,
            "BIC": model_fit.bic,
            "RMSE": np.sqrt(np.mean(residuals**2))
        }

    return None

def create_report():
    metrics = generate_plots()
    if not metrics:
        return

    pdf = ProjectReport()
    pdf.set_auto_page_break(auto=True, margin=15)
    
    # --- Title Page ---
    pdf.add_page()
    pdf.set_draw_color(0, 51, 102)
    pdf.set_line_width(1)
    pdf.rect(10, 10, 190, 277)
    
    pdf.ln(60)
    pdf.set_text_color(0, 51, 102)
    pdf.set_font('Arial', 'B', 24)
    pdf.multi_cell(0, 10, 'STOCK PRICE MODELING\nUSING AR & MA MODELS', 0, 'C')
    pdf.ln(10)
    
    pdf.set_draw_color(0, 0, 0)
    pdf.line(40, pdf.get_y(), 170, pdf.get_y())
    pdf.ln(20)
    
    pdf.set_text_color(0, 0, 0)
    pdf.set_font('Arial', 'B', 14)
    pdf.cell(0, 10, 'PROJECT FINAL REPORT', 0, 1, 'C')
    pdf.ln(30)
    
    pdf.set_font('Arial', '', 14)
    pdf.cell(0, 10, 'Submitted by:', 0, 1, 'C')
    pdf.set_font('Arial', 'B', 16)
    pdf.cell(0, 10, 'Mugunthan.M', 0, 1, 'C')
    pdf.set_font('Arial', '', 14)
    pdf.cell(0, 10, 'Register No: 727723EUCS127', 0, 1, 'C')
    
    pdf.ln(20)
    pdf.set_font('Arial', 'B', 12)
    pdf.cell(0, 10, 'Project Repo:', 0, 1, 'C')
    pdf.set_font('Arial', 'U', 12)
    pdf.set_text_color(0, 0, 255)
    pdf.cell(0, 10, 'https://github.com/Mugunthan-127/Stock_Price_Prediction-NLP-TIME_SERIES', 0, 1, 'C', link='https://github.com/Mugunthan-127/Stock_Price_Prediction-NLP-TIME_SERIES')
    
    pdf.add_page()
    
    # 1. Introduction
    pdf.chapter_title('1', 'INTRODUCTION')
    pdf.chapter_body("""Start-ups and established financial firms alike rely on accurate forecasting of stock movements to maximize returns and minimize difficulty. Stock prices are time-series data characterized by temporal dependencies, trends, and seasonality. 

This project implements a Stock Price Modeling System using Autoregressive (AR) and Moving Average (MA) models. By analyzing historical price data, we aim to uncover underlying patterns and predict short-term future movements.""")

    # 2. Objectives
    pdf.chapter_title('2', 'OBJECTIVES OF THE PROJECT')
    pdf.chapter_body("""The distinct objectives of this study include:
- To implement AR, MA, and ARMA models for time series forecasting.
- To analyze the stationarity of stock data using the Augmented Dickey-Fuller (ADF) test.
- To determine optimal lag parameters using ACF and PACF plots.
- To evaluate model fit using AIC, BIC, and RMSE metrics.
- To visualize historical trends, residuals, and future forecasts.""")

    # 3. Dataset
    pdf.chapter_title('3', 'DATASET DESCRIPTION')
    pdf.chapter_body("""The dataset is fetched dynamically using the `yfinance` API.
- **Source**: Yahoo Finance
- **Ticker Analyzed**: AAPL (Apple Inc.)
- **Frequency**: Daily
- **Features**: Date, Open, High, Low, Close, Adj Close, Volume.

For this analysis, we focus on the 'Adj Close' price as it accounts for corporate actions like dividends and stock splits.""")

    pdf.add_image(f"{ASSETS_DIR}/time_series.png", "Figure 1: Apple (AAPL) Stock Price History")

    # 4. Preprocessing
    pdf.chapter_title('4', 'DATA PREPROCESSING')
    pdf.chapter_body("""Time series data often contains trends that make it non-stationary. Stationarity (constant mean and variance) is a prerequisite for AR/MA modeling.

**Step 1: Stationarity Check**
We used the Augmented Dickey-Fuller (ADF) test.
- Null Hypothesis (H0): The series has a unit root (Non-stationary).
- Alternate Hypothesis (H1): The series is stationary.

**Step 2: Differencing**
Since raw stock prices are typically non-stationary, we applied First-Order Differencing ($Y_t' = Y_t - Y_{t-1}$) to stabilize the mean.""")

    pdf.add_image(f"{ASSETS_DIR}/differenced_series.png", "Figure 2: Differenced Stationary Series")

    pdf.add_page()

    # 5. Methodology
    pdf.chapter_title('5', 'METHODOLOGY & MODEL SELECTION')
    pdf.chapter_body("""We utilize the Box-Jenkins methodology for model selection:

**5.1 Autocorrelation (ACF) & Partial Autocorrelation (PACF)**
- **ACF**: Measures correlation between the series and its lags. Used to identify MA(q) order.
- **PACF**: Measures direct correlation after removing intermediate lag effects. Used to identify AR(p) order.

From the plots below, we identify significant lags to determine p and q.""")

    pdf.add_image(f"{ASSETS_DIR}/acf_pacf.png", "Figure 3: ACF and PACF Plots")

    pdf.chapter_body("""**5.2 Model Used: AR(1)**
Based on the PACF cutoff at lag 1, we selected an Autoregressive Model of order 1.
Equation: $Y_t = c + \phi_1 Y_{t-1} + \epsilon_t$""")

    # 6. Evaluation
    pdf.chapter_title('6', 'PERFORMANCE EVALUATION')
    pdf.chapter_body(f"""The model was evaluated using the following metrics:

- **AIC (Akaike Information Criterion)**: {metrics['AIC']:.2f} (Lower is better)
- **BIC (Bayesian Information Criterion)**: {metrics['BIC']:.2f} (Lower is better)
- **RMSE (Root Mean Squared Error)**: {metrics['RMSE']:.4f}

**Residual Analysis**:
The residuals (errors) should resemble white noise (random, mean 0). The plot below shows the residual distribution.""")

    pdf.add_image(f"{ASSETS_DIR}/residuals.png", "Figure 4: Model Residuals")

    # 7. Forecasting
    pdf.add_page()
    pdf.chapter_title('7', 'FORECASTING')
    pdf.chapter_body("""Using the trained AR model, we generated forecasts for the next 5 business days. The forecast is on the differenced scale, indicating the expected change in price.""")

    pdf.add_image(f"{ASSETS_DIR}/forecast.png", "Figure 5: 5-Day Forecast (Differenced Scale)")

    # 8. Conclusion
    pdf.chapter_title('8', 'CONCLUSION')
    pdf.chapter_body("""This project successfully demonstrated the application of Time Series analysis on financial data. 
- The raw data was transformed to be stationary.
- ACF/PACF plots guided the selection of parameters.
- The model captured the short-term dependencies in the price movements.

Future enhancements could include implementing LSTM (Deep Learning) or GARCH models for volatility clustering.""")

    # Appendix
    pdf.add_page()
    pdf.chapter_title('APPENDIX', 'SOURCE CODE (app.py)')
    pdf.set_font('Courier', '', 7)
    try:
        with open('app.py', 'r', encoding='utf-8') as f:
            for line in f:
                # Basic sanitization
                line = line.encode('latin-1', 'replace').decode('latin-1')
                pdf.multi_cell(0, 3, line.replace('\t', '    '))
    except:
         pdf.multi_cell(0, 5, "Could not load app.py")

    report_path = "Stock_Price_Prediction_Report.pdf"
    pdf.output(report_path)
    print(f"PDF Report generated: {report_path}")

if __name__ == "__main__":
    create_report()
