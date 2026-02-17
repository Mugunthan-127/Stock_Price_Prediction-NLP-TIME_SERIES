from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_squared_error
import numpy as np

def train_model(timeseries, order):
    """
    Trains an ARIMA model with the specified order (p, d, q).
    For AR(p), use order=(p, 0, 0).
    For MA(q), use order=(0, 0, q).
    For ARMA(p, q), use order=(p, 0, q).
    """
    try:
        model = ARIMA(timeseries, order=order)
        model_fit = model.fit()
        return model_fit
    except Exception as e:
        print(f"Error training model with order {order}: {e}")
        return None

def predict_future(model_fit, steps=5):
    """
    Forecasting future steps.
    """
    try:
        forecast = model_fit.forecast(steps=steps)
        return forecast
    except Exception as e:
        print(f"Error forecasting: {e}")
        return None
