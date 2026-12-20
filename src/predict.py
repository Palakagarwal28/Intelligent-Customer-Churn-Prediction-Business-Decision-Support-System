"""Input validation, prediction, local explanation, and retention recommendations."""

from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import (
    INTERNET_ADDON_COLS,
    METADATA_PATH,
    MODEL_PATH,
    VALID_CATEGORIES,
)


def load_artifacts() -> tuple[Any, dict[str, Any]]:
    """Load persisted model pipeline and metadata with clear error messages."""
    if not MODEL_PATH.exists() or not METADATA_PATH.exists():
        raise FileNotFoundError(
            "Model artifacts not found. Run `python -m src.train` from the Task-1 "
            "directory to train and save the pipeline first."
        )
    try:
        model = joblib.load(MODEL_PATH)
        with METADATA_PATH.open("r", encoding="utf-8") as f:
            metadata = json.load(f)
    except Exception as exc:
        raise RuntimeError(f"Failed to load saved model artifacts: {exc}") from exc
    return model, metadata


def validate_and_normalize_input(raw_input: dict[str, Any]) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Validate customer attributes, enforce domain consistency, return (df, errors, warnings)."""
    errors: list[str] = []
    warnings: list[str] = []
    data = dict(raw_input)

    # Check categorical fields
    for col, allowed in VALID_CATEGORIES.items():
        if col not in data:
            errors.append(f"Missing required field: '{col}'.")
            continue
        val = data[col]
        if col == "SeniorCitizen":
            if val in ("Yes", True, "1", 1):
                data[col] = 1
            elif val in ("No", False, "0", 0):
                data[col] = 0
            else:
                errors.append(f"Invalid SeniorCitizen value: {val!r}. Expected 0 or 1.")
        else:
            if val not in allowed:
                errors.append(f"Invalid value {val!r} for '{col}'. Allowed: {allowed}.")

    # Check numeric fields
    for col, min_val, max_val in [
        ("tenure", 0, 120),
        ("MonthlyCharges", 0.01, 500.0),
        ("TotalCharges", 0.0, 20000.0),
    ]:
        if col not in data:
            errors.append(f"Missing required numeric field: '{col}'.")
            continue
        try:
            num = float(data[col])
            if np.isnan(num) or np.isinf(num):
                errors.append(f"'{col}' must be a finite number.")
            elif num < min_val or num > max_val:
                errors.append(
                    f"'{col}' ({num}) is outside the valid range [{min_val}, {max_val}]."
                )
            else:
                data[col] = int(round(num)) if col == "tenure" else round(num, 2)
        except (TypeError, ValueError):
            errors.append(f"'{col}' must be numeric, got {data[col]!r}.")

    if errors:
        return pd.DataFrame(), errors, warnings

    # Logical consistency checks & gentle warnings
    if data["tenure"] == 0 and data["TotalCharges"] > 0:
        warnings.append(
            "Tenure is 0 months, so TotalCharges was automatically aligned to $0.00."
        )
        data["TotalCharges"] = 0.0
    elif data["tenure"] > 0 and data["TotalCharges"] < data["MonthlyCharges"] * 0.5:
        warnings.append(
            "TotalCharges is unusually low relative to MonthlyCharges × tenure; "
            "please double-check billing inputs."
        )

    if data["PhoneService"] == "No" and data["MultipleLines"] == "Yes":
        warnings.append("MultipleLines set to 'No' because PhoneService is 'No'.")
        data["MultipleLines"] = "No"

    if data["InternetService"] == "No":
        changed = [c for c in INTERNET_ADDON_COLS if data[c] == "Yes"]
        if changed:
            warnings.append(
                f"Disabled internet add-ons ({', '.join(changed)}) because InternetService is 'No'."
            )
            for c in changed:
                data[c] = "No"

    ordered_cols = [
        "gender",
        "SeniorCitizen",
        "Partner",
        "Dependents",
        "tenure",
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
        "MonthlyCharges",
        "TotalCharges",
    ]
    df = pd.DataFrame([{c: data[c] for c in ordered_cols}])
    return df, errors, warnings


def _explain_single_prediction(
    model: Any,
    customer_df: pd.DataFrame,
    baseline_profile: dict[str, Any],
    base_proba: float,
    top_k: int = 8,
) -> list[dict[str, Any]]:
    """Compute local sensitivity contributions by replacing each feature with the cohort baseline.

    Positive impact = feature raises predicted churn probability relative to a typical customer.
    Negative impact = feature lowers predicted churn probability relative to a typical customer.
    """
    contributions = []
    for col in customer_df.columns:
        val = customer_df.iloc[0][col]
        base_val = baseline_profile[col]
        # Skip if already equal to baseline (categorical exact match or very close numeric)
        if str(val) == str(base_val):
            continue
        perturbed = customer_df.copy()
        perturbed[col] = base_val
        # Keep add-on consistency when toggling base services
        if col == "InternetService" and base_val == "No":
            for addon in INTERNET_ADDON_COLS:
                perturbed[addon] = "No"
        if col == "PhoneService" and base_val == "No":
            perturbed["MultipleLines"] = "No"
        p_without = float(model.predict_proba(perturbed)[0, 1])
        delta_pp = (base_proba - p_without) * 100.0
        contributions.append(
            {
                "feature": col,
                "customer_value": str(val),
                "baseline_value": str(base_val),
                "impact_pp": round(delta_pp, 2),
                "direction": "Increases risk" if delta_pp > 0 else "Lowers risk",
            }
        )
    contributions.sort(key=lambda x: abs(x["impact_pp"]), reverse=True)
    return contributions[:top_k]


def _build_retention_actions(customer: dict[str, Any], prob: float) -> list[str]:
    """Generate practical, human-reviewable retention actions tailored to risk drivers."""
    actions = []
    if customer.get("Contract") == "Month-to-month":
        actions.append(
            "Contract upgrade incentive: Offer a 1-year loyalty plan discount or fee waiver to evaluate retention impact (A/B test first)."
        )
    if customer.get("tenure", 99) <= 6:
        actions.append(
            "Early-tenure onboarding check-in: Trigger a proactive welcome call and verify billing/installation satisfaction."
        )
    if customer.get("InternetService") == "Fiber optic" and (
        customer.get("OnlineSecurity") == "No" or customer.get("TechSupport") == "No"
    ):
        actions.append(
            "Service & support check: Audit fiber line reliability/speed and offer a trial bundle of TechSupport & OnlineSecurity."
        )
    if customer.get("PaymentMethod") == "Electronic check":
        actions.append(
            "Payment friction reduction: Invite customer to enroll in autopay (bank transfer/card) with a small one-time bill credit."
        )
    if customer.get("SeniorCitizen") == 1 and customer.get("TechSupport") == "No":
        actions.append(
            "Dedicated support option: Route to priority human support with plain-language plan review."
        )
    if float(customer.get("MonthlyCharges", 0)) >= 80:
        actions.append(
            "Price-value review: Confirm customer is using all billed add-ons and offer right-sized plan alternatives if underutilized."
        )
    if not actions:
        if prob >= 0.35:
            actions.append(
                "Account review: Schedule a brief customer-health check to confirm satisfaction and rule out service issues."
            )
        else:
            actions.append(
                "Standard care: No aggressive retention discount needed; maintain service quality and avoid unnecessary outreach fatigue."
            )
    return actions


def predict_customer(
    raw_input: dict[str, Any],
    model: Any | None = None,
    metadata: dict[str, Any] | None = None,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Validate input, predict churn probability, explain drivers, and suggest actions."""
    if model is None or metadata is None:
        model, metadata = load_artifacts()

    customer_df, errors, warnings = validate_and_normalize_input(raw_input)
    if errors:
        return {"ok": False, "errors": errors, "warnings": warnings}

    active_threshold = (
        float(threshold)
        if threshold is not None
        else float(metadata["thresholds"]["best_f1_cv"])
    )
    prob = float(model.predict_proba(customer_df)[0, 1])
    pred_flag = int(prob >= active_threshold)

    if prob >= 0.60:
        risk_tier = "High Risk"
    elif prob >= 0.30:
        risk_tier = "Medium Risk"
    else:
        risk_tier = "Low Risk"

    local_factors = _explain_single_prediction(
        model=model,
        customer_df=customer_df,
        baseline_profile=metadata["baseline_profile"],
        base_proba=prob,
    )
    normalized_dict = customer_df.iloc[0].to_dict()
    actions = _build_retention_actions(normalized_dict, prob)

    return {
        "ok": True,
        "warnings": warnings,
        "probability": round(prob, 4),
        "probability_pct": round(prob * 100, 1),
        "threshold_used": round(active_threshold, 2),
        "predicted_class": "Likely to Churn" if pred_flag == 1 else "Likely to Stay",
        "predicted_flag": pred_flag,
        "risk_tier": risk_tier,
        "local_factors": local_factors,
        "recommended_actions": actions,
        "disclaimer": (
            "This score is a probabilistic estimate based on historical patterns—NOT a guarantee "
            "that a customer will churn or stay. Correlation does not prove causation. "
            "Human review is required before offering discounts or contacting customers."
        ),
    }


if __name__ == "__main__":
    sample_high_risk = {
        "gender": "Female",
        "SeniorCitizen": 1,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 2,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "Yes",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 95.50,
        "TotalCharges": 191.00,
    }
    res = predict_customer(sample_high_risk)
    print(json.dumps(res, indent=2))
