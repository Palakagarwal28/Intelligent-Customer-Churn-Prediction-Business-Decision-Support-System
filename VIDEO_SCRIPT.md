# Mandatory 5–10 Minute Explanation Video Guide

**Target Length:** ~7–8 minutes  
**Tip:** Record your screen showing the notebooks (`01` & `02`), key charts, and live **Streamlit app** (`python -m streamlit run app.py`). Explain every decision in your **own words** rather than reading slides verbatim.

---

## 0:00 – 0:50 | 1. Problem Statement & Dataset
- Introduce the goal: predict **which telecom customers are likely to churn** and explain **why**, as an end-to-end reproducible ML system (not just a single `.fit()` call).
- Dataset: **IBM Telco Customer Churn** (`7,043` rows × `21` columns). Target = `Churn` (`Yes=1`: `1,869` / `26.54%`, `No=0`: `5,174` / `73.46%`).
- Mention what a positive prediction means: a **probabilistic risk signal**, not a guarantee.
- Revenue hook: churners are `26.5%` of customers but **`30.5%` of monthly revenue (`$139,131/mo`)**!

## 0:50 – 1:50 | 2. Data Cleaning & Preprocessing *(Show Notebook 01)*
- Walk through the **4 real findings** from `src/data_prep.py`:
  1. `TotalCharges` loaded as string due to **11 blank spaces** — verified **all 11 have `tenure == 0`**, so filled deterministically with `0.0` (no median distortion, zero leakage!).
  2. **22 non-ID duplicate rows** — inspected them and **retained** them because they are distinct customers on identical basic starter plans (`tenure=1`, ~$19.55–$20.20).
  3. Harmonized `'No internet service'` / `'No phone service'` → `'No'` to remove redundant dummy encodings while keeping `InternetService` and `PhoneService`.
  4. `0` invalid numeric values, `0` IQR outliers; dropped `customerID` before modeling.
- Emphasize **leakage prevention**: row-level cleaning only; scalers/encoders/threshold tuning happen strictly inside CV on the training split.

## 1:50 – 3:05 | 3. EDA & Feature Engineering *(Show EDA Figures 1–5)*
- Class imbalance (`2.77:1`) → why accuracy alone is misleading (always-predict-"No" gets `73.5%`!).
- Highlight **Contract** (`42.7%` MTM vs `2.8%` 2-year), **Tenure** (`52.9%` in `0–6m`), **Fiber optic** (`41.9%`, rising to **`55.0%`** without security/tech support), and **Electronic check** (`45.3%` vs `15.2%` credit-card autopay).
- **Bonus standout insight — Simpson's Paradox check!** Explain how `StreamingTV/Movies` looked like higher churn when phone-only customers (`7.4%` churn) were pooled into `'No'`, but **reversed sign** when restricted strictly to internet subscribers (`n=5,517`)!
- Explain `TelcoFeatureEngineer` (12 row-wise domain features like `num_services`, `charge_delta`, `has_fiber_no_support`) and be honest about the **ablation check** (`CV ROC-AUC 0.8461 → 0.8462`, `CV F1 0.5926 → 0.5944`).

## 3:05 – 4:05 | 4. Models Tested & Why *(Show Notebook 02 & `eval_01`)*
- Stratified **80/20 split** (`5,634` train / `1,409` held-out test, `random_state=42`) + **5-fold Stratified CV** inside `sklearn.pipeline.Pipeline`.
- Compared **6 diverse classifiers**: Logistic Regression (default & balanced), Decision Tree, Random Forest, Gradient Boosting, and **HistGradientBoosting**.
- Why **`HistGradientBoosting`** won: highest CV ROC-AUC (`0.8490 ± 0.0112`), strong PR-AUC (`0.6620`), best probability calibration (**Brier = `0.1350`** vs balanced models `0.158–0.165`), and tiny train–test gap (`0.0210`).

## 4:05 – 5:15 | 5. Evaluation Metrics, Thresholds & Interpretability *(Show `eval_02`–`eval_06`)*
- Show ROC & PR curves, then walk through the **3 thresholds** (`t=0.50` default vs `t=0.34` CV F1-optimal vs `t=0.15` CV cost-optimal assuming FN=$500, FP=$75).
- Explain the **FP vs FN trade-off**: default `t=0.50` misses `183` churners (Recall `51.1%`), while `t=0.34` catches `279/374` (`74.6%` recall) and cuts illustrative cost by **35%** (`$98,475 → $63,925`).
- Top permutation-importance features: **`Contract`**, **`tenure`**, **`MonthlyCharges`**, **`InternetService`**, **`PhoneService`**, **`TechSupport`**.
- Overfitting check: learning curve converges smoothly, gap **`0.0210 < 0.05`**.
- Fairness audit: `gender` shows strong parity; **Senior citizens** have higher churn (`44.1%`) and higher FPR (`66.1%` at `t=0.15`), proving human review is essential.

## 5:15 – 6:30 | 6. Live Prediction Demonstration *(Show Streamlit App)*
- Demo **High-Risk Preset** (New Fiber, MTM, Electronic Check, Senior, no support) → show probability, risk tier, **local factor explanation chart**, tailored retention actions, and disclaimer.
- Switch to **Low-Risk Preset** (Loyal 2-year DSL + Security/TechSupport + AutoPay) → contrast score and factors.
- Briefly adjust the **Threshold slider** to show recall/decision changing dynamically.
- Mention **Batch CSV Scoring** tab (show template download / scored table).
- Mention input validation (e.g., disabling internet add-ons if `InternetService = No`).

## 6:30 – 7:30 | 7. Top Five Insights & Retention Recommendations
1. Revenue-weighted prioritization (`30.5%` MRR from `26.5%` of customers).
2. Annual-contract upgrade incentives for month-to-month customers (A/B test first).
3. Structured 90-day onboarding for `0–6m` new subscribers.
4. Fiber reliability audits + Security/TechSupport trial bundles.
5. Autopay migration incentives for Electronic check payers (plus senior-friendly human support).

## 7:30 – 8:15 | 8. Challenges, Limitations & Conclusion
- **Correlation ≠ causation**: observational patterns don't guarantee intervention success — validate via **A/B tests**.
- **Data limitations**: cross-sectional snapshot (no timestamps, usage drops, support tickets, or outage logs); illustrative cost assumptions.
- **Human-in-the-loop**: verify billing/outage issues before offering discounts and monitor drift/fairness quarterly.
- Close cleanly with summary and link to GitHub repo.

---

### Upload Checklist
- [ ] Duration between **5 and 10 minutes**
- [ ] Audio clear, screen text readable (zoom browser/notebook to 110–125%)
- [ ] Uploaded to **Google Drive** ("Anyone with the link can view") or **YouTube Unlisted**
- [ ] Link pasted into `README.md` and submission form
