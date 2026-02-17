import numpy as np
from sklearn.metrics import mean_squared_error

def get_model_metrics(model_fit, original_data=None, predictions=None):
    """
    Extracts AIC, BIC and calculates RMSE if predictions provided.
    """
    metrics = {
        "AIC": model_fit.aic,
        "BIC": model_fit.bic,
    }
    
    if original_data is not None and predictions is not None:
        try:
            # Ensure lengths match for RMSE
            min_len = min(len(original_data), len(predictions))
            rmse = np.sqrt(mean_squared_error(original_data[:min_len], predictions[:min_len]))
            metrics["RMSE"] = rmse
        except Exception:
            metrics["RMSE"] = "N/A (Shape mismatch)"
            
    return metrics
