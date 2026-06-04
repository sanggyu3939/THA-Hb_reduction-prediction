"""Preprocessing utilities for THA hemoglobin reduction prediction."""

from __future__ import annotations

import pandas as pd

HB_COLS = [
    "POD1_Hb", "POD2_Hb", "POD3_Hb", "POD4_Hb",
    "POD5_Hb", "POD6_Hb", "POD7_Hb",
]

FEATURES = [
    "age", "sex", "BMI", "preop_Hb", "preop_platelet",
    "preop_creatinine", "preop_albumin", "hypertension",
    "diabetes mellitus", "cardiovascular disease",
    "cerebrovascular disease", "chronic lung disease",
    "chronic kidney disease", "anticoagulant", "antiplatelet",
    "마취방법", "수술시간_min", "ASA_등급",
]

NUMERIC_COLS = [
    "age", "BMI", "preop_Hb", "preop_platelet", "preop_creatinine",
    "preop_albumin", "수술시간_min", "ASA_등급", "hypertension",
    "diabetes mellitus", "cardiovascular disease", "cerebrovascular disease",
    "chronic lung disease", "chronic kidney disease", "anticoagulant", "antiplatelet",
]

CATEGORICAL_COLS = ["sex", "마취방법"]
TARGET = "Hb_reduction"


def remove_transfusion(df: pd.DataFrame) -> pd.DataFrame:
    """Remove patients who received intraoperative or postoperative transfusion."""
    transfusion_cols = [
        "수술후_수혈여부", "수술중_수혈여부",
        "postop_transfusion", "intraop_transfusion",
    ]
    out = df.copy()
    for col in transfusion_cols:
        if col in out.columns:
            out = out[out[col] == 0].copy()
    return out


def build_outcome(df: pd.DataFrame) -> pd.DataFrame:
    """Create postoperative minimum Hb and Hb reduction variables."""
    out = df.copy()
    out["preop_Hb"] = pd.to_numeric(out["preop_Hb"], errors="coerce")
    for col in HB_COLS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    out["post_min_Hb"] = out[HB_COLS].min(axis=1)
    out[TARGET] = out["preop_Hb"] - out["post_min_Hb"]
    return out


def fit_preprocessor(df: pd.DataFrame):
    """Fit simple imputation rules and one-hot feature columns on development data."""
    x_raw = df[FEATURES].copy()
    numeric_impute = x_raw[NUMERIC_COLS].apply(pd.to_numeric, errors="coerce").median()
    categorical_impute = {
        col: x_raw[col].mode(dropna=True)[0] for col in CATEGORICAL_COLS
    }
    x = transform_features(x_raw, numeric_impute, categorical_impute)
    train_columns = x.columns.tolist()
    return numeric_impute, categorical_impute, train_columns


def transform_features(
    x_raw: pd.DataFrame,
    numeric_impute,
    categorical_impute,
    train_columns: list[str] | None = None,
) -> pd.DataFrame:
    """Apply imputation and one-hot encoding."""
    x = x_raw.copy()
    for col in NUMERIC_COLS:
        x[col] = pd.to_numeric(x[col], errors="coerce")
        x[col] = x[col].fillna(numeric_impute[col])
    for col in CATEGORICAL_COLS:
        x[col] = x[col].fillna(categorical_impute[col])
    x = pd.get_dummies(x, drop_first=True)
    if train_columns is not None:
        x = x.reindex(columns=train_columns, fill_value=0)
    return x
