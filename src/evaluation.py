"""Evaluation utilities."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, median_absolute_error, r2_score
from sklearn.linear_model import LinearRegression


def calculate_metrics(y_true, y_pred) -> dict[str, float]:
    return {
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "MedAE": float(median_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


def recalibrate_regression(pred_df: pd.DataFrame, dataset_name: str):
    """Linear recalibration: Observed = alpha + beta * Predicted."""
    df = pred_df.copy()
    x_cal = df["Predicted"].values.reshape(-1, 1)
    y_cal = df["Observed"].values
    model = LinearRegression()
    model.fit(x_cal, y_cal)
    df["Predicted_recal"] = model.predict(x_cal)
    metrics = calculate_metrics(df["Observed"], df["Predicted_recal"])
    result = pd.DataFrame([{ 
        "Dataset": dataset_name,
        "Intercept": round(float(model.intercept_), 4),
        "Slope": round(float(model.coef_[0]), 4),
        **{k: round(v, 4) for k, v in metrics.items()},
    }])
    return df, model, result
