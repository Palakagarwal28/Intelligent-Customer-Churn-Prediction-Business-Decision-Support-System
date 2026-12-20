"""Reusable, leakage-free feature engineering and preprocessing pipelines.

All custom transformers inherit from scikit-learn's BaseEstimator and
TransformerMixin so they compose cleanly inside sklearn Pipelines and can be
serialized with joblib and reused identically during training and inference.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import INTERNET_ADDON_COLS

# Numeric & categorical feature lists AFTER TelcoFeatureEngineer runs
ENGINEERED_NUMERIC_COLS = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "num_services",
    "num_security_services",
    "num_streaming_services",
    "avg_monthly_charge_actual",
    "charge_delta",
    "charge_per_service",
    "is_new_customer",
    "is_auto_payment",
    "has_fiber_no_support",
    "senior_no_support",
    "has_family",
]

ENGINEERED_CATEGORICAL_COLS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "tenure_group",
]

BASE_NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]

BASE_CATEGORICAL_COLS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
]

SECURITY_COLS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport"]
STREAMING_COLS = ["StreamingTV", "StreamingMovies"]


class TelcoFeatureEngineer(BaseEstimator, TransformerMixin):
    """Domain-motivated, row-wise feature engineering for Telco Churn.

    Every feature is computed strictly from the input row itself (zero
    cross-row fitting), eliminating any possibility of train/test leakage.
    """

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        df = X.copy()

        # Total subscribed add-on & base services (0 to 8)
        df["num_services"] = (
            (df["PhoneService"] == "Yes").astype(int)
            + (df["MultipleLines"] == "Yes").astype(int)
            + sum((df[c] == "Yes").astype(int) for c in INTERNET_ADDON_COLS)
        )

        # Security / support bundle adoption (0 to 4)
        df["num_security_services"] = sum(
            (df[c] == "Yes").astype(int) for c in SECURITY_COLS
        )

        # Entertainment / streaming adoption (0 to 2)
        df["num_streaming_services"] = sum(
            (df[c] == "Yes").astype(int) for c in STREAMING_COLS
        )

        # Actual historical average monthly charge (safe when tenure == 0)
        tenure_safe = df["tenure"].clip(lower=1)
        df["avg_monthly_charge_actual"] = np.where(
            df["tenure"] == 0,
            df["MonthlyCharges"],
            df["TotalCharges"] / tenure_safe,
        )

        # Recent bill vs. historical average (proxy for recent price hike / plan upgrade)
        df["charge_delta"] = df["MonthlyCharges"] - df["avg_monthly_charge_actual"]

        # Effective price per active service (measures perceived value/cost density)
        df["charge_per_service"] = df["MonthlyCharges"] / (df["num_services"] + 1.0)

        # Lifecycle & risk indicators
        df["is_new_customer"] = (df["tenure"] <= 6).astype(int)
        df["is_auto_payment"] = (
            df["PaymentMethod"].astype(str).str.contains("automatic", case=False)
        ).astype(int)
        df["has_fiber_no_support"] = (
            (df["InternetService"] == "Fiber optic")
            & (df["TechSupport"] == "No")
            & (df["OnlineSecurity"] == "No")
        ).astype(int)
        df["senior_no_support"] = (
            (df["SeniorCitizen"] == 1) & (df["TechSupport"] == "No")
        ).astype(int)
        df["has_family"] = (
            (df["Partner"] == "Yes") | (df["Dependents"] == "Yes")
        ).astype(int)

        # Human-readable tenure cohort (non-linear lifecycle buckets)
        df["tenure_group"] = pd.cut(
            df["tenure"],
            bins=[-1, 6, 12, 24, 48, 72],
            labels=["0-6m", "7-12m", "13-24m", "25-48m", "49-72m"],
        ).astype(str)

        return df


def build_preprocessor(
    use_engineered_features: bool = True,
    scale_numeric: bool = True,
) -> ColumnTransformer:
    """Create a ColumnTransformer for numeric and categorical features."""
    num_cols = ENGINEERED_NUMERIC_COLS if use_engineered_features else BASE_NUMERIC_COLS
    cat_cols = (
        ENGINEERED_CATEGORICAL_COLS
        if use_engineered_features
        else BASE_CATEGORICAL_COLS
    )

    num_transformer = StandardScaler() if scale_numeric else "passthrough"
    cat_transformer = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False,
        drop="if_binary",
    )

    return ColumnTransformer(
        transformers=[
            ("num", num_transformer, num_cols),
            ("cat", cat_transformer, cat_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )
