"""Central configuration for the Customer Churn Prediction & DSS project."""

from pathlib import Path

# Project paths (resolved relative to Task-1 root)
PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
CLEAN_DATA_PATH = PROJECT_ROOT / "data" / "processed" / "telco_churn_cleaned.csv"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

MODEL_PATH = ARTIFACTS_DIR / "best_model.joblib"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"
MODEL_COMPARISON_PATH = ARTIFACTS_DIR / "model_comparison.csv"
CLASSIFICATION_REPORT_PATH = ARTIFACTS_DIR / "classification_report.txt"
FEATURE_IMPORTANCE_PATH = ARTIFACTS_DIR / "feature_importance.csv"
FAIRNESS_AUDIT_PATH = ARTIFACTS_DIR / "fairness_audit.csv"
DATA_QUALITY_REPORT_PATH = ARTIFACTS_DIR / "data_quality_report.json"

# Reproducibility settings
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# Column definitions
ID_COL = "customerID"
TARGET_COL = "Churn"

NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]

BINARY_YES_NO_COLS = [
    "Partner",
    "Dependents",
    "PhoneService",
    "PaperlessBilling",
]

INTERNET_ADDON_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

PHONE_ADDON_COLS = ["MultipleLines"]

RAW_CATEGORICAL_COLS = [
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

# Expected valid domains for input validation in the prediction interface
VALID_CATEGORIES = {
    "gender": ["Female", "Male"],
    "SeniorCitizen": [0, 1],
    "Partner": ["No", "Yes"],
    "Dependents": ["No", "Yes"],
    "PhoneService": ["No", "Yes"],
    "MultipleLines": ["No", "Yes"],
    "InternetService": ["DSL", "Fiber optic", "No"],
    "OnlineSecurity": ["No", "Yes"],
    "OnlineBackup": ["No", "Yes"],
    "DeviceProtection": ["No", "Yes"],
    "TechSupport": ["No", "Yes"],
    "StreamingTV": ["No", "Yes"],
    "StreamingMovies": ["No", "Yes"],
    "Contract": ["Month-to-month", "One year", "Two year"],
    "PaperlessBilling": ["No", "Yes"],
    "PaymentMethod": [
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ],
}

# Business cost assumptions (illustrative, used in threshold sensitivity analysis)
# FN = missed churner (estimated lost gross margin / LTV recovery opportunity)
# FP = unnecessary retention offer / outreach cost for a loyal customer
DEFAULT_COST_FN = 500.0
DEFAULT_COST_FP = 75.0

# Dataset provenance note
DATASET_SOURCE = (
    "IBM Sample Data / Kaggle: Telco Customer Churn "
    "(https://www.kaggle.com/datasets/blastchar/telco-customer-churn)"
)
