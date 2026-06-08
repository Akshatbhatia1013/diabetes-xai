"""
preprocess.py
-------------
Handles all data loading, cleaning, and preparation for the diabetes prediction pipeline.

Key decisions:
- PIMA Indians Diabetes dataset (UCI) — 768 samples, 8 features, binary outcome
- Zero-imputation: Glucose, BloodPressure, SkinThickness, Insulin, BMI cannot be 0
  biologically, so zeros are replaced with column medians
- StandardScaler for normalization (XGBoost doesn't need it, but LR does)
- 80/20 stratified split to preserve class imbalance ratio
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os


# Columns where 0 is biologically impossible → treat as missing
ZERO_IMPUTE_COLS = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

FEATURE_COLS = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age"
]
TARGET_COL = "Outcome"


def load_data(filepath: str) -> pd.DataFrame:
    """Load CSV dataset from filepath."""
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Dataset not found at {filepath}. Run: python main.py --download")
    df = pd.read_csv(filepath)
    print(f"[preprocess] Loaded {len(df)} rows, {df.shape[1]} columns")
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Replace biologically impossible zeros with column medians.
    This is a standard preprocessing step for the PIMA dataset.
    """
    df = df.copy()
    for col in ZERO_IMPUTE_COLS:
        n_zeros = (df[col] == 0).sum()
        if n_zeros > 0:
            median_val = df[col][df[col] != 0].median()
            df[col] = df[col].replace(0, median_val)
            print(f"[preprocess] {col}: replaced {n_zeros} zeros with median={median_val:.2f}")
    return df


def split_and_scale(df: pd.DataFrame, test_size: float = 0.2, random_state: int = 42):
    """
    Stratified train/test split + StandardScaler fit on train only.
    Returns: X_train, X_test, y_train, y_test, scaler, feature_names
    """
    X = df[FEATURE_COLS].values
    y = df[TARGET_COL].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=random_state
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"[preprocess] Train: {X_train_scaled.shape}, Test: {X_test_scaled.shape}")
    print(f"[preprocess] Class balance (train) — 0: {(y_train==0).sum()}, 1: {(y_train==1).sum()}")

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler, FEATURE_COLS


def run_preprocessing(filepath: str):
    """Full preprocessing pipeline. Returns everything needed for training."""
    df = load_data(filepath)
    df = clean_data(df)
    return split_and_scale(df)
