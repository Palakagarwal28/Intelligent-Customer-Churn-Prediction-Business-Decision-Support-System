# Model Evaluation Summary & Business Insights Report

**Project:** Intelligent Customer Churn Prediction & Business Decision Support System  
**Dataset:** IBM Sample Data / Kaggle Telco Customer Churn (`N = 7,043` rows, `21` columns; `Churn = Yes`: `1,869` / `26.54%`)  
**Selected Final Model:** `HistGradientBoostingClassifier` (scikit-learn pipeline with `TelcoFeatureEngineer` + `OneHotEncoder`)  
**Random Seed / Split:** `random_state = 42`, Stratified 80/20 split (`5,634` train / `1,409` strictly held-out test)

---

## 1. Data Quality & Preprocessing Summary

| Check | Result | Decision & Justification |
|---|---|---|
| Raw shape | 7,043 rows × 21 columns | Verified SHA-256 checksum recorded in `artifacts/data_quality_report.json` |
| Unique `customerID` | 7,043 | Identifier dropped prior to modeling |
| Literal `NaN` values | 0 | No standard missing values |
| Blank/whitespace `TotalCharges` | **11 rows** | **All 11 have `tenure == 0` and `Churn == 'No'`**. Imputed deterministically with `0.0` (unbilled new customers; zero leakage) |
| Exact duplicate rows | 0 | None present |
| Duplicate rows (excluding `customerID`) | **22 rows** | **Retained** — distinct customer IDs on identical basic starter plans (`tenure=1`, phone-only, ~$19.55–$20.20); some have different churn outcomes |
| Category inconsistencies | 0 mismatches | Harmonized `'No internet service'` / `'No phone service'` → `'No'` to eliminate redundant dummy columns |
| Invalid values / IQR outliers | 0 / 0 | No negative tenure, non-positive charges, or statistical outliers |
| Class imbalance | **73.46% No / 26.54% Yes** (`2.77 : 1`) | Used stratified splitting and imbalance-aware metrics (PR-AUC, Recall, Precision, F1, ROC-AUC, Brier) — not accuracy alone |

---

## 2. Feature Engineering Ablation Check

Before model selection, we tested whether our 12 domain-motivated row-wise engineered features (`num_services`, `num_security_services`, `num_streaming_services`, `avg_monthly_charge_actual`, `charge_delta`, `charge_per_service`, `is_new_customer`, `is_auto_payment`, `has_fiber_no_support`, `senior_no_support`, `has_family`, `tenure_group`) improved 5-fold Stratified CV on Logistic Regression:

| Feature Set | CV ROC-AUC | CV PR-AUC | CV F1 |
|---|---|---|---|
| Baseline (19 raw features) | 0.8461 | 0.6613 | 0.5926 |
| Engineered (+12 domain features) | **0.8462** (+0.0002) | 0.6612 (−0.0001) | **0.5944** (+0.0018) |

**Takeaway:** Modest, honest improvement on CV F1 (+0.0018) and ROC-AUC (+0.0002) without harming generalization; retained for downstream interpretability and interaction modeling.

---

## 3. Model Comparison (5-Fold Stratified CV & Held-Out Test Set)

| Model | CV ROC-AUC (Mean ± Std) | Test ROC-AUC | Test PR-AUC | Test F1 (t=0.50) | Test Recall (t=0.50) | Test Precision (t=0.50) | Test Brier | Train–Test AUC Gap |
|---|---|---|---|---|---|---|---|---|
| **HistGradientBoosting** ✅ | **0.8490 ± 0.0112** | **0.8471** | **0.6620** | 0.5805 | 0.5107 | 0.6725 | **0.1350** | **0.0210** |
| Random Forest | 0.8481 | 0.8469 | 0.6593 | 0.6397 | 0.7834 | 0.5406 | 0.1580 | 0.0376 |
| Gradient Boosting | 0.8480 | 0.8485 | 0.6624 | 0.5670 | 0.4920 | 0.6691 | 0.1347 | 0.0234 |
| Logistic Regression | 0.8465 | 0.8456 | 0.6533 | 0.5779 | 0.5107 | 0.6655 | 0.1363 | 0.0058 |
| Logistic Regression (Balanced) | 0.8463 | 0.8456 | 0.6533 | 0.6276 | 0.8021 | 0.5155 | 0.1649 | 0.0059 |
| Decision Tree | 0.8291 | 0.8334 | 0.6147 | 0.6148 | 0.6337 | 0.5970 | 0.1394 | 0.0157 |

### Why `HistGradientBoosting` Was Selected
1. **Highest cross-validated discrimination:** Best 5-fold Stratified CV ROC-AUC (`0.8490 ± 0.0112`) and near-best Test PR-AUC (`0.6620`), avoiding selection on a single lucky test split.
2. **Superior probability calibration:** Brier score of **`0.1350`** (much better than class-weighted Random Forest `0.1580` or balanced Logistic Regression `0.1649`), which matters directly when using probabilities for risk tiers and threshold decisions.
3. **Low overfitting risk:** Train–Test AUC gap is only **`0.0210`** (well below the `0.05` watch threshold), confirmed by the converging learning curve in `reports/figures/eval_05_overfitting_learning_curve.png`.
4. **Why we do NOT rely on Accuracy alone:** A naive classifier predicting `"No"` for every customer achieves **73.46%** accuracy while catching **0%** of churners. Balanced models show higher raw F1 at `t = 0.50` only because `class_weight="balanced"` shifts predicted probabilities upward — proper threshold tuning on a calibrated model achieves the same or better trade-off cleanly.

**Tuned Hyperparameters:** `{"model__l2_regularization": 5.0, "model__learning_rate": 0.05, "model__max_depth": 3, "model__max_iter": 120}`

---

## 4. Decision Threshold Analysis & FP vs FN Business Trade-Off

All thresholds below were selected strictly on **5-fold CV out-of-fold probabilities on the training set** (no test-set peeking), then evaluated once on the held-out test set (`1,409` customers; `374` actual churners, `1,035` retained).

Illustrative business cost assumptions:
- **False Negative (FN):** Missed churner → estimated loss **USD 500** (lost margin / replacement CAC).
- **False Positive (FP):** Unnecessary retention outreach/discount to a loyal customer → estimated cost **USD 75**.

| Operating Point | Threshold | Accuracy | Precision | Recall | F1 | TN | FP | FN | TP | Illustrative Cost |
|---|---|---|---|---|---|---|---|---|---|---|
| Default Cutoff | `0.50` | 0.8041 | 0.6725 | 0.5107 | 0.5805 | 942 | 93 | 183 | 191 | USD 98,475 |
| **Balanced F1-Optimal (App Default)** | **`0.34`** | 0.7771 | 0.5602 | **0.7460** | **0.6399** | 816 | 219 | 95 | 279 | USD 63,925 (**−35%**) |
| Aggressive Cost-Optimal | `0.15` | 0.6650 | 0.4369 | **0.9064** | 0.5896 | 598 | 437 | 35 | 339 | **USD 50,275 (−49%)** |

**Business interpretation:** Lowering the threshold from `0.50` to `0.34` catches **88 additional churners** (279 vs 191) at the expense of 126 more false positives — cutting expected cost by ~35%. Lowering further to `0.15` catches **90.6%** of churners but flags many loyal customers (437 FP), so it should only be paired with **low-cost automated nudges** (e.g., helpful onboarding emails) rather than expensive discounts.

---

## 5. Feature Importance (Permutation Importance on Held-Out Test Set)

Top 10 predictors ranked by mean ROC-AUC drop when randomly shuffled (`n_repeats = 15`):

1. **`Contract`** (0.0926 ± 0.0079)
2. **`tenure`** (0.0626 ± 0.0050)
3. **`MonthlyCharges`** (0.0179 ± 0.0045)
4. **`InternetService`** (0.0118 ± 0.0033)
5. **`PhoneService`** (0.0098 ± 0.0015)
6. **`TechSupport`** (0.0055 ± 0.0013)
7. **`StreamingMovies`** (0.0048 ± 0.0021)
8. **`PaymentMethod`** (0.0045 ± 0.0011)
9. **`OnlineSecurity`** (0.0035 ± 0.0019)
10. **`OnlineBackup`** (0.0029 ± 0.0011)

*(See `reports/figures/eval_04_feature_importance.png` and `artifacts/reference_lr_coefficients.csv` for complementary directional odds ratios from the reference Logistic Regression model.)*

---

## 6. Subgroup Fairness Audit (Held-Out Test Set @ `t = 0.15`)

| Group | Subgroup | N | Actual Churn | Flagged Rate | Recall (TPR) | FPR | Precision | ROC-AUC |
|---|---|---|---|---|---|---|---|---|
| `gender` | Female | 687 | 28.1% | 54.9% | 90.7% | 40.9% | 46.4% | 0.8481 |
| `gender` | Male | 722 | 25.1% | 55.3% | 90.6% | 43.4% | 41.1% | 0.8472 |
| `SeniorCitizen` | Non-Senior (0) | 1,187 | 23.3% | 50.5% | 88.4% | 39.0% | 40.7% | 0.8499 |
| `SeniorCitizen` | Senior (1) | 222 | **44.1%** | **79.7%** | 96.9% | **66.1%** | 53.7% | 0.7821 |
| `Contract` | Month-to-month | 773 | 42.6% | 87.8% | 95.7% | 82.0% | 46.4% | 0.7538 |
| `Contract` | One year | 300 | 12.0% | 26.3% | 66.7% | 20.8% | 30.4% | 0.7657 |
| `Contract` | Two year | 336 | 2.7% | 5.4% | 0.0% | 5.5% | 0.0% | 0.7389 |

**Audit takeaways:** Gender parity is strong (`Recall` 90.7% vs 90.6%, `ROC-AUC` 0.8481 vs 0.8472). However, **Senior citizens** experience a much higher base churn rate (44.1% vs 23.3%) and much higher false positive rate (66.1% vs 39.0% at aggressive `t = 0.15`), underscoring the need for **respectful, support-oriented outreach and human review** rather than automatic punitive actions.

---

## 7. Seven Evidence-Based Business Insights & Retention Recommendations

> **Important:** All findings reflect **statistical associations (correlations) in historical data — they do NOT prove causation**. Proposed interventions should be tested via controlled **A/B experiments** before full rollout.

1. **Revenue concentration in churners:** Churned customers are **26.5%** of accounts (`1,869 / 7,043`) but **30.5% of total monthly revenue** (**USD 139,130.85/month** of USD 456,116.60) due to higher median bills (**USD 79.65** vs **USD 64.43**). *Action:* Prioritize retention budgets by **probability × monthly revenue** rather than probability alone.
2. **Contract commitment strongly separates churn:** Month-to-month customers churn at **42.7%** (`n=3,875`) vs **11.3%** (1-year) and **2.8%** (2-year) — and `Contract` is the **#1 permutation predictor** (AUC drop `0.0926`). *Action:* A/B test modest annual-plan incentives (e.g., 1-month credit or waived fee) for satisfied month-to-month customers past month 3.
3. **First 6 months represent peak lifecycle vulnerability:** Median tenure of churners is **10.0 months** vs **38.0 months** for retained accounts. Month-to-month customers in `0–6m` churn at **55.2%** (`n=1,413`). *Action:* Build a structured **90-day onboarding program** (welcome check-in, installation verification, first-bill walkthrough).
4. **Fiber optic without support bundles is a critical hotspot:** Fiber optic subscribers churn at **41.9%** (`n=3,096`) vs **19.0%** DSL and **7.4%** phone-only; Fiber customers lacking both `OnlineSecurity` and `TechSupport` (`n=1,765`) churn at **55.0%**. *Action:* Audit Fiber reliability, pricing competitiveness, and outage complaints; pilot bundled TechSupport/Security trials.
5. **Electronic check correlates with ~3× higher churn than autopay:** Electronic check users churn at **45.3%** (`n=2,365`) vs **15.2%–16.7%** for automatic bank/card payments (reaching **53.2%** for Fiber + Electronic check). *Action:* Offer a friction-free autopay migration prompt with a small one-time bill credit and track retention lift via A/B test.
6. **Support/security add-ons show large protective associations (Simpson's paradox verified):** Among internet subscribers only (`n=5,517`), `OnlineSecurity` is associated with **14.6% vs 41.8%** churn (**−27.2 pp**) and `TechSupport` with **15.2% vs 41.6%** (**−26.5 pp**). Streaming add-ons reverse direction when unconfounded (`−3.5 pp` to `−3.7 pp`) — proving why segment-level analysis is vital. *Action:* Cross-sell security/support bundles to high-bill internet customers using opt-in trials.
7. **Senior citizens face elevated churn (41.7% vs 23.6%):** While `gender` shows near parity (26.9% vs 26.2%), senior subscribers churn at **+18.1 pp** higher rates. *Action:* Provide accessible, plain-language billing summaries and priority human tech support for senior accounts.

---

## 8. Operational Deployment & Mandatory Human Review

- **How the business can use this model:** Run weekly batch scoring (`app.py` Tab 2) to segment accounts into **High Risk (≥60%)**, **Medium Risk (30–59%)**, and **Low Risk (<30%)**, then route High-Risk high-value accounts to a retention queue while sending low-cost educational nudges to Medium-Risk customers.
- **Where human review is STILL required:**
  - Verify active service outages, unresolved support tickets, or billing disputes *before* offering a discount (don't try to "buy off" an outage!).
  - Approve margin-impacting discounts for high-value accounts and enforce contact-frequency caps to prevent customer fatigue.
  - Monitor model drift quarterly (retrain/recalibrate when churn rates, pricing plans, or competitor offers shift) and audit subgroup parity across protected attributes.
- **Key Limitations:** Cross-sectional dataset without timestamps, usage telemetry, customer-service sentiment, or competitor pricing; illustrative cost assumptions (`FN=USD 500`, `FP=USD 75`); IBM sample data may not generalize directly to another telecom's customer base.
