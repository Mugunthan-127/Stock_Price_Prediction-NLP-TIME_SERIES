import plotly.graph_objects as go
import plotly.express as px
from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

def plot_time_series(series, title="Stock Price Time Series"):
    """
    Generates an interactive line chart for the time series.
    """
    fig = px.line(series, x=series.index, y=series.values, title=title, labels={'y': 'Price', 'x': 'Date'})
    fig.update_layout(template="plotly_dark")
    return fig

def plot_acf_pacf_interactive(series, lags=40):
    """
    Generates interactive ACF and PACF plots using Plotly.
    Calculating ACF/PACF manually for Plotly since statsmodels returns matplotlib figure.
    """
    from statsmodels.tsa.stattools import acf, pacf
    
    # Calculate ACF and PACF
    acf_values = acf(series, nlags=lags)
    pacf_values = pacf(series, nlags=lags)
    
    # Create lags array
    lags_arr = np.arange(len(acf_values))
    
    # ACF Plot
    fig_acf = go.Figure()
    fig_acf.add_trace(go.Bar(x=lags_arr, y=acf_values, name='ACF'))
    # Add confidence intervals (approximate 95% CI is +/- 1.96/sqrt(N))
    conf_interval = 1.96 / np.sqrt(len(series))
    fig_acf.add_shape(type="line", x0=0, y0=conf_interval, x1=lags, y1=conf_interval, line=dict(color="red", dash="dash"))
    fig_acf.add_shape(type="line", x0=0, y0=-conf_interval, x1=lags, y1=-conf_interval, line=dict(color="red", dash="dash"))
    fig_acf.update_layout(title="Autocorrelation Function (ACF)", xaxis_title="Lags", yaxis_title="ACF", template="plotly_dark")

    # PACF Plot
    fig_pacf = go.Figure()
    fig_pacf.add_trace(go.Bar(x=lags_arr, y=pacf_values, name='PACF'))
    fig_pacf.add_shape(type="line", x0=0, y0=conf_interval, x1=lags, y1=conf_interval, line=dict(color="red", dash="dash"))
    fig_pacf.add_shape(type="line", x0=0, y0=-conf_interval, x1=lags, y1=-conf_interval, line=dict(color="red", dash="dash"))
    fig_pacf.update_layout(title="Partial Autocorrelation Function (PACF)", xaxis_title="Lags", yaxis_title="PACF", template="plotly_dark")

    return fig_acf, fig_pacf

def plot_residuals(residuals):
    """
    Plots residual diagnostics: Line plot, Histogram (KDE), and QQ Plot.
    """
    # Residuals over time
    fig_res = px.line(residuals, title="Residuals over Time")
    fig_res.update_layout(template="plotly_dark")
    
    # Histogram
    fig_hist = px.histogram(residuals, nbins=30, title="Residual Distribution", marginal="box")
    fig_hist.update_layout(template="plotly_dark")
    
    return fig_res, fig_hist
