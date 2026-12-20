"""Data loading, quality auditing, and deterministic cleaning pipeline.

All cleaning operations here are row-level and deterministic (no cross-row
statistics such as means, medians, or scalers are computed), ensuring zero
data leakage before the train/test split.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import (
    CLEAN_DATA_PATH,
    DATA_QUALITY_REPORT_PATH,
    ID_COL,
    INTERNET_ADDON_COLS,
    NUMERIC_COLS,
    PHONE_ADDON_COLS,
    RAW_DATA_PATH,
    TARGET_COL,
)


def compute_sha256(path: Path) -> str:
    """Compute SHA-256 checksum of a file for reproducibility tracking."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_raw_data(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw Telco Customer Churn CSV."""
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset not found at: {path}")
    return pd.read_csv(path)


def audit_raw_data(df: pd.DataFrame) -> dict[str, Any]:
    """Generate a comprehensive data-quality audit dictionary."""
    tc_stripped = df["TotalCharges"].astype(str).str.strip()
    blank_tc_mask = tc_stripped == ""
    tc_numeric = pd.to_numeric(tc_stripped, errors="coerce")

    # IQR outlier counts on numeric columns
    iqr_outliers: dict[str, dict[str, Any]] = {}
    temp_num = df[["tenure", "MonthlyCharges"]].copy()
    temp_num["TotalCharges"] = tc_numeric
    for col in NUMERIC_COLS:
        series = temp_num[col].dropna()
        q1, q3 = float(series.quantile(0.25)), float(series.quantile(0.75))
        iqr = q3 - q1
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        count = int(((series < lower) | (series > upper)).sum())
        iqr_outliers[col] = {
            "q1": round(q1, 2),
            "q3": round(q3, 2),
            "iqr": round(iqr, 2),
            "lower_fence": round(lower, 2),
            "upper_fence": round(upper, 2),
            "outlier_count": count,
            "min": round(float(series.min()), 2),
            "max": round(float(series.max()), 2),
        }

    # Check consistency between PhoneService / InternetService and add-on flags
    phone_inconsistent = int(
        ((df["PhoneService"] == "No") & (df["MultipleLines"] != "No phone service")).sum()
    )
    internet_inconsistent = sum(
        int(
            ((df["InternetService"] == "No") & (df[c] != "No internet service")).sum()
        )
        for c in INTERNET_ADDON_COLS
    )

    churn_counts = df[TARGET_COL].value_counts(dropna=False).to_dict()
    total_rows = len(df)
    yes_count = int(churn_counts.get("Yes", 0))
    no_count = int(churn_counts.get("No", 0))

    # Inspect non-ID duplicates
    feature_target_cols = [c for c in df.columns if c != ID_COL]
    non_id_dup_rows = int(df.duplicated(subset=feature_target_cols).sum())
    feature_only_cols = [c for c in df.columns if c not in {ID_COL, TARGET_COL}]
    feature_only_dup_rows = int(df.duplicated(subset=feature_only_cols).sum())

    # Negative/invalid numeric checks
    invalid_tenure = int((df["tenure"] < 0).sum())
    invalid_monthly = int((df["MonthlyCharges"] <= 0).sum())
    invalid_total = int((tc_numeric.dropna() < 0).sum())

    return {
        "shape_raw": [int(df.shape[0]), int(df.shape[1])],
        "columns": list(df.columns),
        "dtypes_raw": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "unique_customer_ids": int(df[ID_COL].nunique()),
        "missing_values_literal_null": {
            col: int(cnt) for col, cnt in df.isna().sum().items() if cnt > 0
        },
        "blank_total_charges_count": int(blank_tc_mask.sum()),
        "blank_total_charges_all_tenure_zero": bool(
            (df.loc[blank_tc_mask, "tenure"] == 0).all()
        ),
        "blank_total_charges_customer_ids": df.loc[blank_tc_mask, ID_COL].tolist(),
        "blank_total_charges_churn_counts": (
            df.loc[blank_tc_mask, TARGET_COL].value_counts().to_dict()
        ),
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "non_id_duplicate_rows_incl_target": non_id_dup_rows,
        "non_id_duplicate_rows_features_only": feature_only_dup_rows,
        "category_inconsistencies": {
            "phone_service_mismatch": phone_inconsistent,
            "internet_service_mismatch": internet_inconsistent,
        },
        "invalid_values": {
            "negative_tenure": invalid_tenure,
            "non_positive_monthly_charges": invalid_monthly,
            "negative_total_charges": invalid_total,
        },
        "iqr_outliers": iqr_outliers,
        "target_distribution": {
            "No": no_count,
            "Yes": yes_count,
            "churn_rate": round(yes_count / total_rows, 4),
            "imbalance_ratio_no_to_yes": round(no_count / yes_count, 2),
        },
        "redundant_categories_found": {
            "MultipleLines": int((df["MultipleLines"] == "No phone service").sum()),
            **{
                c: int((df[c] == "No internet service").sum())
                for c in INTERNET_ADDON_COLS
            },
        },
        "preprocessing_decisions": [
            "Strip whitespace from string columns and convert TotalCharges to float64.",
            (
                "Impute 11 blank TotalCharges values with 0.0 because all 11 rows have "
                "tenure == 0 (newly signed customers not yet billed for a full cycle)."
            ),
            (
                "Retain the 22 duplicate feature+target rows (excluding customerID) because "
                "they belong to distinct customerIDs on identical basic plans (e.g., tenure=1, "
                "phone-only); removing them would distort true base-rate frequency."
            ),
            (
                "Harmonize 'No internet service' -> 'No' across 6 internet add-on columns and "
                "'No phone service' -> 'No' in MultipleLines to remove redundant dummy columns, "
                "while keeping InternetService and PhoneService explicitly."
            ),
            "Preserve all valid numeric values (zero IQR outliers detected).",
            (
                "Drop customerID before modeling (non-predictive unique identifier) and map "
                "Churn ('No'->0, 'Yes'->1) as binary target."
            ),
        ],
    }


def clean_telco_data(df: pd.DataFrame) -> pd.DataFrame:
    """Apply deterministic, leakage-free cleaning rules to the raw dataframe."""
    cleaned = df.copy()

    # 1. Strip whitespace from string columns
    for col in cleaned.select_dtypes(include=["object", "string"]).columns:
        cleaned[col] = cleaned[col].astype(str).str.strip()

    # 2. Convert TotalCharges to numeric; fill tenure==0 blanks with 0.0
    cleaned["TotalCharges"] = pd.to_numeric(
        cleaned["TotalCharges"].replace("", np.nan), errors="coerce"
    )
    blank_mask = cleaned["TotalCharges"].isna()
    if blank_mask.any():
        if not (cleaned.loc[blank_mask, "tenure"] == 0).all():
            non_zero_missing = int(
                (cleaned.loc[blank_mask, "tenure"] != 0).sum()
            )
            raise ValueError(
                f"Unexpected {non_zero_missing} missing TotalCharges rows with tenure != 0. "
                "Handle inside train-fitted imputer instead of filling 0."
            )
        cleaned.loc[blank_mask, "TotalCharges"] = 0.0

    # 3. Validate numeric bounds
    cleaned["tenure"] = cleaned["tenure"].astype(int)
    cleaned["MonthlyCharges"] = cleaned["MonthlyCharges"].astype(float)
    cleaned["TotalCharges"] = cleaned["TotalCharges"].astype(float)
    cleaned["SeniorCitizen"] = cleaned["SeniorCitizen"].astype(int)

    # 4. Harmonize redundant 'No internet service' / 'No phone service' levels
    for col in INTERNET_ADDON_COLS:
        cleaned[col] = cleaned[col].replace("No internet service", "No")
    for col in PHONE_ADDON_COLS:
        cleaned[col] = cleaned[col].replace("No phone service", "No")

    # 5. Enforce exact consistency when base service is 'No'
    no_phone = cleaned["PhoneService"] == "No"
    cleaned.loc[no_phone, "MultipleLines"] = "No"
    no_internet = cleaned["InternetService"] == "No"
    for col in INTERNET_ADDON_COLS:
        cleaned.loc[no_internet, col] = "No"

    return cleaned


def run_data_prep(
    raw_path: Path = RAW_DATA_PATH,
    clean_path: Path = CLEAN_DATA_PATH,
    audit_path: Path = DATA_QUALITY_REPORT_PATH,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Run full data audit, clean dataset, and persist outputs."""
    raw_df = load_raw_data(raw_path)
    audit = audit_raw_data(raw_df)
    audit["raw_file_sha256"] = compute_sha256(raw_path)

    cleaned_df = clean_telco_data(raw_df)
    audit["shape_cleaned"] = [int(cleaned_df.shape[0]), int(cleaned_df.shape[1])]
    audit["missing_after_cleaning"] = int(cleaned_df.isna().sum().sum())

    clean_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(clean_path, index=False)

    audit_path.parent.mkdir(parents=True, exist_ok=True)
    with audit_path.open("w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)

    return cleaned_df, audit


if __name__ == "__main__":
    df_clean, report = run_data_prep()
    print(f"Cleaned shape: {df_clean.shape}")
    print(f"Missing after cleaning: {report['missing_after_cleaning']}")
    print(f"Target distribution: {report['target_distribution']}")
    print(f"IQR outlier counts: "
          f"{ {k: v['outlier_count'] for k, v in report['iqr_outliers'].items()} }")
    print(f"Saved cleaned CSV to: {CLEAN_DATA_PATH}")
    print(f"Saved quality report to: {DATA_QUALITY_REPORT_PATH}")
