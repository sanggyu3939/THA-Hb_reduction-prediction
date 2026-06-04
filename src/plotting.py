"""Plotting utilities."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def save_figure(path: str | Path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=300, bbox_inches="tight")


def plot_hb_trajectory(df: pd.DataFrame, output_path: str | Path | None = None):
    hb_vars = ["preop_Hb", "POD1_Hb", "POD2_Hb", "POD3_Hb", "POD4_Hb", "POD5_Hb", "POD6_Hb", "POD7_Hb"]
    labels = ["Preop", "POD1", "POD2", "POD3", "POD4", "POD5", "POD6", "POD7"]
    means = df[hb_vars].mean()
    stds = df[hb_vars].std()
    x = np.arange(len(hb_vars))
    plt.figure(figsize=(8, 5))
    plt.plot(x, means, marker="o", linewidth=2)
    plt.fill_between(x, means - stds, means + stds, alpha=0.2)
    plt.xticks(x, labels)
    plt.ylabel("Hemoglobin (g/dL)")
    plt.xlabel("Time point")
    plt.title("Hemoglobin trajectory after total hip arthroplasty")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    if output_path:
        save_figure(output_path)
    plt.show()


def plot_observed_vs_predicted(pred_df: pd.DataFrame, y_col: str = "Predicted", output_path: str | Path | None = None):
    observed = pred_df["Observed"]
    predicted = pred_df[y_col]
    plt.figure(figsize=(6, 6))
    plt.scatter(observed, predicted, alpha=0.7)
    min_val = min(observed.min(), predicted.min())
    max_val = max(observed.max(), predicted.max())
    plt.plot([min_val, max_val], [min_val, max_val], "--")
    rmse = mean_squared_error(observed, predicted) ** 0.5
    mae = mean_absolute_error(observed, predicted)
    r2 = r2_score(observed, predicted)
    plt.text(min_val + 0.05 * (max_val - min_val), max_val - 0.12 * (max_val - min_val), f"RMSE = {rmse:.3f}\nMAE = {mae:.3f}\nR² = {r2:.3f}", fontsize=10)
    plt.xlabel("Observed Hb reduction (g/dL)")
    plt.ylabel("Predicted Hb reduction (g/dL)")
    plt.tight_layout()
    if output_path:
        save_figure(output_path)
    plt.show()


def plot_calibration(pred_df: pd.DataFrame, pred_col: str = "Predicted", output_path: str | Path | None = None):
    df_plot = pred_df.copy()
    df_plot["bin"] = pd.qcut(df_plot[pred_col], 10, duplicates="drop")
    cal = df_plot.groupby("bin")[["Observed", pred_col]].mean().reset_index()
    plt.figure(figsize=(6, 6))
    plt.plot(cal[pred_col], cal["Observed"], marker="o", linewidth=2)
    min_val = min(df_plot["Observed"].min(), df_plot[pred_col].min())
    max_val = max(df_plot["Observed"].max(), df_plot[pred_col].max())
    plt.plot([min_val, max_val], [min_val, max_val], "--")
    plt.xlabel("Predicted Hb reduction (g/dL)")
    plt.ylabel("Observed Hb reduction (g/dL)")
    plt.tight_layout()
    if output_path:
        save_figure(output_path)
    plt.show()
