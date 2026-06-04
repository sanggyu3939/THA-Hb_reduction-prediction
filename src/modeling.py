"""Model definitions for THA hemoglobin reduction prediction."""

from __future__ import annotations

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.neural_network import MLPRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor


def get_regression_models(random_state: int = 2026):
    """Return model dictionary used in the comparative evaluation."""
    return {
        "Linear regression": LinearRegression(),
        "Ridge regression": Ridge(alpha=1.0),
        "Random forest": RandomForestRegressor(
            n_estimators=500,
            max_depth=None,
            min_samples_split=2,
            min_samples_leaf=1,
            random_state=random_state,
            n_jobs=-1,
        ),
        "Gradient boosting": GradientBoostingRegressor(
            n_estimators=500,
            learning_rate=0.03,
            max_depth=3,
            subsample=0.90,
            random_state=random_state,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=800,
            max_depth=4,
            learning_rate=0.03,
            subsample=0.90,
            colsample_bytree=0.90,
            min_child_weight=2,
            reg_lambda=1.0,
            objective="reg:squarederror",
            random_state=random_state,
        ),
        "LightGBM": LGBMRegressor(
            n_estimators=800,
            learning_rate=0.03,
            num_leaves=31,
            subsample=0.90,
            colsample_bytree=0.90,
            random_state=random_state,
            verbose=-1,
        ),
        "Multilayer perceptron": MLPRegressor(
            hidden_layer_sizes=(64, 32),
            activation="relu",
            solver="adam",
            alpha=0.0001,
            batch_size=32,
            learning_rate_init=0.001,
            max_iter=1000,
            random_state=random_state,
        ),
    }
