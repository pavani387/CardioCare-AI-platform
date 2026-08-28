"""
Clinical Preprocessing & Feature Engineering Pipeline.
Calculates atherogenic ratios, heart rate reserve, and formats features for Scikit-Learn.
"""

from typing import List, Tuple
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.dataset import CATEGORICAL_FEATURES, NUMERICAL_FEATURES, TARGET_COLUMN


class ClinicalFeatureEngineer(BaseEstimator, TransformerMixin):
    """Engineers clinically validated cardiovascular ratios."""

    def __init__(self):
        self.engineered_cols = [
            "chol_to_hdl_ratio",
            "ldl_to_hdl_ratio",
            "tg_to_hdl_ratio",
            "heart_rate_reserve_pct",
            "metabolic_risk_score"
        ]

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X_out = X.copy()
        if not isinstance(X_out, pd.DataFrame):
            X_out = pd.DataFrame(X_out)

        hdl_safe = X_out["hdl"].replace(0, 1.0)
        X_out["chol_to_hdl_ratio"] = (X_out["cholesterol"] / hdl_safe).round(2)
        X_out["ldl_to_hdl_ratio"] = (X_out["ldl"] / hdl_safe).round(2)
        X_out["tg_to_hdl_ratio"] = (X_out["triglycerides"] / hdl_safe).round(2)

        pred_max_hr = 220 - X_out["age"]
        X_out["heart_rate_reserve_pct"] = (
            (X_out["max_heart_rate"] / pred_max_hr.replace(0, 1.0)) * 100
        ).clip(30, 120).round(1)

        X_out["metabolic_risk_score"] = (
            (X_out["bmi"] > 28).astype(int)
            + (X_out["resting_bp"] >= 135).astype(int)
            + (X_out["cholesterol"] >= 200).astype(int)
            + (X_out["diabetes"] == 1).astype(int)
            + (X_out["smoking"] == 1).astype(int)
        )

        return X_out


def build_preprocessing_pipeline(
    categorical_features: List[str] = CATEGORICAL_FEATURES,
    numerical_features: List[str] = NUMERICAL_FEATURES
) -> Pipeline:
    """Builds an end-to-end scikit-learn preprocessing pipeline."""
    feature_engineer = ClinicalFeatureEngineer()
    all_num = numerical_features + feature_engineer.engineered_cols

    num_transformer = Pipeline([
        ("scaler", StandardScaler())
    ])

    cat_transformer = Pipeline([
        ("onehot", OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_transformer, all_num),
            ("cat", cat_transformer, categorical_features)
        ],
        remainder="drop"
    )

    full_pipeline = Pipeline([
        ("feature_engineer", feature_engineer),
        ("preprocessor", preprocessor)
    ])

    return full_pipeline


def prepare_train_test_data(
    df: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.Series]:
    """Separates features X and target y."""
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]
    return X, y
