# Intelligent Customer Churn Prediction & Business Decision Support System

End-to-end, reproducible machine learning solution predicting telecom customer churn, explaining individual risk drivers, evaluating business cost trade-offs, and providing an interactive **Streamlit Decision Support App**.

> **Assessment:** DevTech IT Solution — Ability Assessment Task  
> **Dataset:** IBM Sample Data / Kaggle Telco Customer Churn (`WA_Fn-UseC_-Telco-Customer-Churn.csv`)

---

## Key Results at a Glance

- **Dataset:** `7,043` customers, `21` columns (`26.54%` churn rate, `2.77:1` imbalance ratio; `$139,130.85/month` MRR lost to churn = `30.5%` of total revenue)
- **Selected Model:** **`HistGradientBoostingClassifier`** (wrapped in a leakage-free scikit-learn `Pipeline`)
  - **5-Fold Stratified CV ROC-AUC:** `0.8490 ± 0.0112`
  - **Held-Out Test ROC-AUC:** `0.8471` | **Test PR-AUC:** `0.6620` | **Brier Score:** `0.1350`
  - **Overfitting Check:** Train–Test AUC gap = `0.0210` (well below `0.05` watch threshold)
- **Model Comparison (5-Fold Stratified CV & Held-Out Test Set):**

  | Model | CV ROC-AUC | Test ROC-AUC | Test PR-AUC | Test F1 (t=0.50) | Test Recall (t=0.50) | Test Precision (t=0.50) | Test Brier | Train–Test Gap |
  |---|---|---|---|---|---|---|---|---|
  | **HistGradientBoosting** *(Selected)* | **0.8490 ± 0.0112** | **0.8471** | **0.6620** | 0.5805 | 0.5107 | 0.6725 | **0.1350** | **0.0210** |
  | Random Forest | 0.8481 | 0.8469 | 0.6593 | 0.6397 | 0.7834 | 0.5406 | 0.1580 | 0.0376 |
  | Gradient Boosting | 0.8480 | 0.8485 | 0.6624 | 0.5670 | 0.4920 | 0.6691 | 0.1347 | 0.0234 |
  | Logistic Regression | 0.8465 | 0.8456 | 0.6533 | 0.5779 | 0.5107 | 0.6655 | 0.1363 | 0.0058 |
  | Logistic Regression (Balanced) | 0.8463 | 0.8456 | 0.6533 | 0.6276 | 0.8021 | 0.5155 | 0.1649 | 0.0059 |
  | Decision Tree | 0.8291 | 0.8334 | 0.6147 | 0.6148 | 0.6337 | 0.5970 | 0.1394 | 0.0157 |

- **Operating Thresholds (tuned on CV out-of-fold predictions — zero test-set peeking):**
  - Default `t = 0.50`: Recall `51.1%` | Precision `67.3%` | F1 `0.5805` | Accuracy `80.4%`
  - **Balanced F1-Optimal `t = 0.34` (App Default):** Recall **`74.6%`** | Precision **`56.0%`** | F1 **`0.6399`** | Cost **−35%** vs default
  - Cost-Optimal `t = 0.15` (illustrative `FN=$500, FP=$75`): Recall **`90.6%`** | Precision `43.7%` | Cost **−49%** vs default

---

## Key Visualizations

| EDA: Core Churn Drivers | High-Risk Segment Heatmaps |
|---|---|
| ![Core Churn Drivers](reports/figures/eda_03_core_categorical_drivers.png) | ![Segment Heatmaps](reports/figures/eda_05_segment_heatmaps.png) |

| Model Comparison (CV & Test) | Threshold & Confusion Matrix Analysis |
|---|---|
| ![Model Comparison](reports/figures/eval_01_model_comparison.png) | ![Threshold Analysis](reports/figures/eval_03_confusion_and_threshold.png) |

| Feature Importance | Overfitting & Learning Curve |
|---|---|
| ![Feature Importance](reports/figures/eval_04_feature_importance.png) | ![Learning Curve](reports/figures/eval_05_overfitting_learning_curve.png) |

---

## Project Structure

```text
Task-1/
├── data/
│   ├── raw/
│   │   └── WA_Fn-UseC_-Telco-Customer-Churn.csv   # Original raw dataset (untouched)
│   └── processed/
│       └── telco_churn_cleaned.csv                # Deterministically cleaned dataset
├── notebooks/
│   ├── 01_eda_and_data_preparation.ipynb          # Executed EDA & data audit notebook
│   └── 02_modeling_evaluation_interpretation.ipynb# Executed modeling, eval & fairness notebook
├── src/
│   ├── config.py                                  # Paths, constants, valid input domains
│   ├── data_prep.py                               # SHA-256 audit, cleaning & quality report
│   ├── eda_charts.py                              # Publication-grade EDA charts & JSON summary
│   ├── features.py                                # Leakage-free sklearn FeatureEngineer & ColumnTransformer
│   ├── train.py                                   # Ablation, 6-model GridSearchCV, threshold, XAI & fairness
│   └── predict.py                                 # Validation, prediction, local explanation & actions
├── artifacts/
│   ├── best_model.joblib                          # Serialized full sklearn Pipeline
│   ├── metadata.json                              # Hyperparameters, thresholds, metrics, baselines
│   ├── model_comparison.csv                       # Full 6-model CV + test comparison table
│   ├── classification_report.txt                  # Detailed classification reports (t=0.50 & t=0.15)
│   ├── feature_importance.csv                     # Test-set permutation importance
│   ├── reference_lr_coefficients.csv              # Complementary Logistic Regression odds ratios
│   ├── fairness_audit.csv                         # Gender, SeniorCitizen & Contract slice metrics
│   └── data_quality_report.json                   # Complete raw data quality & cleaning audit
├── reports/
│   ├── figures/                                   # 12 high-resolution EDA & evaluation PNGs
│   ├── eda_summary.json                           # Verified segment statistics
│   └── MODEL_EVALUATION_AND_INSIGHTS.md           # Full written evaluation & 7 business insights
├── app.py                                         # Interactive Streamlit Decision Support App
├── VIDEO_SCRIPT.md                                # 5–10 min bullet outline for video
├── PRESENTATION_SCRIPT.md                         # Word-for-word 7.5–8 min presentation script
├── requirements.txt                               # Python dependencies
├── .gitignore
└── README.md
```

---

## Dataset Source & License / Usage Note

- **Dataset:** IBM Sample Data — *Telco Customer Churn*
- **Public Link:** https://www.kaggle.com/datasets/blastchar/telco-customer-churn
- **Usage Note:** Publicly available sample customer dataset commonly used for educational, research, and machine learning benchmarking. Contains no real personally identifiable information (PII). `customerID` is an anonymized alphanumeric identifier and is excluded from model training.

---

## Setup & Installation

**Prerequisites:** Python `3.10+` (tested on Python `3.14.2`, Windows)

```bash
# 1. Navigate to the Task-1 directory
cd Task-1

# 2. (Recommended) Create and activate a virtual environment
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 3. Install dependencies
python -m pip install -r requirements.txt
```

---

## How to Run (Reproducible End-to-End Pipeline)

Run these commands from inside the `Task-1/` directory:

```bash
# Step 1: Audit raw data and generate cleaned CSV + data_quality_report.json
python -m src.data_prep

# Step 2: Generate all 6 EDA visualizations + reports/eda_summary.json
python -m src.eda_charts

# Step 3: Train, tune (5-fold Stratified CV), evaluate, audit, and save model artifacts
python -m src.train

# Step 4 (Optional): Test CLI prediction & local explanation on a sample profile
python -m src.predict

# Step 5: Launch the interactive Streamlit Decision Support App
python -m streamlit run app.py
```

The Streamlit app opens in your browser (typically `http://localhost:8501`) with 4 tabs:
1. **Single Customer Prediction** — presets, validated form, adjustable threshold, local risk factor bar chart, tailored retention actions, and probabilistic disclaimer
2. **Batch CSV Scoring** — downloadable CSV template, row-level validation, risk-tier summary, and scored CSV export
3. **Model Performance & Audit** — cross-model table and all 6 evaluation/fairness figures
4. **EDA & Business Insights** — key revenue KPIs and all 6 EDA figures

---

## Responsible Use, Limitations & Correlation ≠ Causation

- Predictions are **probabilistic risk estimates**, never guarantees that a customer will leave or stay.
- Feature importance and EDA comparisons reveal **associations (correlation), not causation**. Test retention offers via controlled **A/B experiments** before scaling.
- **Human review is required** prior to offering discounts or contacting flagged customers (especially to check active outages, billing disputes, and fairness across senior citizens).
- The dataset is a cross-sectional snapshot lacking timestamps, usage logs, support tickets, and competitor pricing; retrain and recalibrate on live organizational data before production use.

---

## Submission Links

- **GitHub Repository:** https://github.com/Palakagarwal28/Intelligent-Customer-Churn-Prediction-Business-Decision-Support-System
- **Mandatory 5–10 Minute Explanation Video (Google Drive / YouTube Unlisted):** `<Add your viewable video link here>`

---

## Third-Party Acknowledgments & AI Assistance Disclosure

- **Libraries & Documentation:** `pandas`, `numpy`, `scikit-learn`, `scipy`, `joblib`, `matplotlib`, `seaborn`, `streamlit`, `jupyter`/`nbformat` (official documentation referenced).
- **Dataset:** IBM Sample Data / Kaggle Telco Customer Churn.
- **AI Assistance Disclosure:** An AI coding assistant (Antigravity / Gemini) was used to help scaffold the modular Python pipeline, visualization code, Streamlit UI, notebooks, and documentation. All preprocessing decisions, model results, visualizations, notebooks, limitations, and recommendations were reviewed, executed, verified against the dataset outputs, and understood for independent explanation during evaluation.
