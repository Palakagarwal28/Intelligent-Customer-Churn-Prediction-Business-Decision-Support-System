# Word-for-Word Video Presentation Script (7.5 – 8 Minutes)

**Project:** Intelligent Customer Churn Prediction & Business Decision Support System  
**Target Duration:** ~7.5 to 8 minutes (fits comfortably inside the **5–10 minute** requirement)  
**Prep Before Recording:**
1. Open VS Code / browser tabs in order:
   - Tab 1: `notebooks/01_eda_and_data_preparation.ipynb`
   - Tab 2: `notebooks/02_modeling_evaluation_interpretation.ipynb`
   - Tab 3: Streamlit app (`python -m streamlit run app.py` → `http://localhost:8501`)
2. Zoom browser / editor to **110–125%** so text and charts are sharp.
3. Speak naturally — treat this as a guide and put phrases in your own voice.

---

## [0:00 – 0:55] 1. Introduction, Problem Statement & Dataset

**[SCREEN: Show project folder `Task-1/` or README.md]**

> "Hello everyone. Today I'm presenting my end-to-end machine learning project: an **Intelligent Customer Churn Prediction and Business Decision Support System**, built for the DevTech IT Solution ability assessment.
>
> The business problem is straightforward: keeping an existing telecom customer is much cheaper than acquiring a new one. So instead of just training a model and printing an accuracy score, I built a complete, reproducible workflow that predicts which customers are likely to discontinue their service, explains *why* they're at risk, and helps a business decide *what to do about it* — with human review built in.
>
> I'm using the public **IBM Telco Customer Churn dataset**, which has **7,043 customer records and 21 columns**. The target variable is `Churn` — `Yes` means the customer left, `No` means they stayed. Whenever our model flags a customer as positive, it's not making a guarantee — it's giving a **probabilistic risk estimate** so a retention team can prioritize outreach.
>
> One number that immediately shows why this matters: **26.5% of customers churned**, yet they account for **30.5% of monthly recurring revenue — over \$139,000 every single month** — because churners tend to have higher monthly bills."

---

## [0:55 – 1:55] 2. Data Cleaning & Preprocessing

**[SCREEN: Switch to `01_eda_and_data_preparation.ipynb` — scroll through Section 2]**

> "Before touching any model, I ran a full data quality audit using a reusable module called `src/data_prep.py`, and logged the raw file's SHA-256 checksum for reproducibility. Here are the key findings and how I handled each one:
>
> First, **missing values**: there were zero standard NaNs, *but* `TotalCharges` was loaded as a text column because **11 rows had blank spaces**. When I inspected them, **all 11 were brand-new customers with `tenure = 0`** who hadn't completed their first billing cycle yet — and none of them had churned. So filling them with `0.0` is domain-accurate and avoids distorting new-customer records with a median of nearly \$1,400.
>
> Second, **duplicates**: there were zero exact duplicate rows, but **22 duplicates when ignoring `customerID`**. I inspected them instead of blindly dropping them — and they're actually distinct customers on identical basic starter plans, `tenure = 1`, paying around \$20, some who stayed and some who left. So I **kept** them to preserve real base rates.
>
> Third, **category consistency**: I harmonized `'No internet service'` and `'No phone service'` into `'No'` to eliminate redundant dummy columns while keeping `InternetService` and `PhoneService` explicitly. There were **zero invalid numeric values** and **zero IQR outliers**.
>
> Most importantly, every cleaning step here is **row-level and deterministic** — no averages, scalers, or thresholds are computed across the whole dataset — so there is **zero data leakage** before the train/test split."

---

## [1:55 – 3:15] 3. Exploratory Data Analysis & Feature Engineering

**[SCREEN: Scroll through EDA Figures 1 to 5 in Notebook 01 — OR switch to Streamlit Tab 4]**

> "Looking at the target distribution, we have moderate **class imbalance**: **73.5% retained versus 26.5% churned** — roughly a **2.77-to-1 ratio**. That means a dumb model predicting 'No' for everyone would still score **73.5% accuracy** while catching zero churners! That's why we cannot judge models on accuracy alone.
>
> Across the core drivers, four patterns stand out:
> - **Contract type** is the biggest separator: **month-to-month customers churn at 42.7%**, compared to **11.3%** on one-year and just **2.8%** on two-year contracts.
> - **Tenure**: churned customers have a median tenure of **10 months** versus **38 months** for retained ones. In the first **0 to 6 months**, churn hits **52.9%** — and **55.2%** for month-to-month customers in that window.
> - **Internet service**: **Fiber optic** users churn at **41.9%**, compared to **19.0%** for DSL and **7.4%** for phone-only. When Fiber customers lack both Online Security and Tech Support, churn climbs to **55.0%**.
> - **Payment method**: **Electronic check** payers churn at **45.3%**, almost three times the **15–17%** rate of automatic bank or credit-card payers.
>
> One really interesting catch happened with the service add-ons — a classic **Simpson's paradox** check. If you compare `StreamingTV` and `StreamingMovies` across the *entire* harmonized dataset, streaming looks like it increases churn because low-churn phone-only customers get pooled into 'No'. Once I restricted those add-ons strictly to **internet subscribers (`n = 5,517`)**, the sign actually *flipped* — streaming went from positive to slightly lower churn (`−3.5` to `−3.7` percentage points), while `OnlineSecurity` and `TechSupport` showed huge drops of about **27 percentage points**!
>
> On the **feature engineering** side, I built a custom scikit-learn transformer called `TelcoFeatureEngineer` with 12 row-wise features — like `num_services`, `avg_monthly_charge_actual`, `charge_delta`, `is_auto_payment`, `has_fiber_no_support`, and `tenure_group`. I also ran an honest **ablation check** using 5-fold cross-validation: adding these features gave a small lift on Logistic Regression — **ROC-AUC from 0.8461 to 0.8462** and **F1 from 0.5926 to 0.5944** — so it helps modestly without hurting generalization."

---

## [3:15 – 4:15] 4. Models Tested & Why I Chose the Final Model

**[SCREEN: Switch to `02_modeling_evaluation_interpretation.ipynb` — show Ablation & Model Comparison chart `eval_01`]**

> "I used a **stratified 80/20 train/test split** with `random_state = 42` — **5,634 training rows and 1,409 strictly held-out test rows** — preserving the exact 26.5% churn rate in both. Every preprocessing step sits inside a scikit-learn `Pipeline`.
>
> Since this is structured tabular data, I used classical ML models rather than a neural network — so instead of training in 'epochs', tree ensembles grow a tuned number of trees. I tuned and compared **six models** using **5-fold stratified cross-validation**: Logistic Regression, Balanced Logistic Regression, Decision Tree, Random Forest, Gradient Boosting, and **HistGradientBoosting**.
>
> I selected **HistGradientBoosting** — configured with **120 boosting iterations**, `max_depth = 3`, `learning_rate = 0.05`, and L2 regularization of `5.0` — for three reasons:
> 1. **Best cross-validated ROC-AUC**: **0.8490 ± 0.0112** (test ROC-AUC **0.8471**, test PR-AUC **0.6620**).
> 2. **Best probability calibration**: its Brier score is **0.1350**, much cleaner than the class-weighted Random Forest (`0.1580`) or balanced Logistic Regression (`0.1649`).
> 3. **Strong generalization**: the train–test AUC gap is only **0.0210**, well below the 0.05 overfitting threshold.
>
> Notice the balanced models look higher on default F1 at `0.50` only because `class_weight='balanced'` shifts probabilities upward — tuning the decision threshold on a well-calibrated model gives us a cleaner, more flexible operating point."

---

## [4:15 – 5:25] 5. Evaluation Metrics, Thresholds, Interpretability & Fairness

**[SCREEN: Scroll through `eval_02`, `eval_03`, `eval_04`, `eval_05`, and `eval_06` in Notebook 02]**

> "Now let's talk about the **business trade-off between false positives and false negatives**. A **false negative** means we miss a real churner and lose their lifetime value — say, roughly **\$500** illustratively. A **false positive** means we flag a loyal customer and waste a small outreach or discount — say, **\$75**.
>
> To avoid peeking at the test set, I picked decision thresholds strictly using **5-fold CV out-of-fold probabilities on the training data**:
> - At the **default threshold of 0.50**, accuracy is **80.4%**, *but* recall is only **51.1%** — it misses **183 out of 374 churners**, costing **\$98,475**.
> - At the **balanced F1-optimal threshold of 0.34** — which is my app's default — recall jumps to **74.6%** (catching **279 churners**), precision is **56.0%**, F1 reaches **0.6399**, and illustrative cost drops by **35%** to **\$63,925**.
> - At the **cost-optimal threshold of 0.15**, recall hits **90.6%** (missing only **35 churners**) and cost falls by **49%** to **\$50,275** — though with more false alarms, so that cutoff should only trigger *low-cost* nudges, not big discounts.
>
> For **interpretability**, test-set permutation importance shows the top drivers are **`Contract`, `tenure`, `MonthlyCharges`, `InternetService`, `PhoneService`, and `TechSupport`**.
>
> My **learning curve** confirms there's no serious overfitting — the CV curve converges steadily right up to **0.849** with a tight train–test gap of **0.021**.
>
> And my **subgroup fairness audit** shows near-perfect **gender parity** (recall **90.7%** vs **90.6%** at `t = 0.15`), *but* **senior citizens** have a much higher actual churn rate (**44.1% vs 23.3%**) and higher false positive rate (**66.1% vs 39.0%**). That's a great reminder of why automated flagging must always be paired with respectful, human-reviewed support."

---

## [5:25 – 6:40] 6. Live Prediction Demonstration

**[SCREEN: Switch to Streamlit App (`http://localhost:8501`) — Tab 1]**

> "Here is the working **Streamlit Decision Support App**, which has four tabs: Single Customer Prediction, Batch CSV Scoring, Model Performance & Audit, and EDA & Business Insights.
>
> Let's start on **Single Customer Prediction** using the **High-Risk Profile** preset: a senior citizen on a month-to-month Fiber optic plan, `tenure = 2 months`, paying by electronic check, with no Tech Support or Online Security, and a \$95.50 monthly bill.
>
> **[Click 'Predict Churn Risk']**
>
> The model classifies this customer as **Likely to Churn** with an estimated probability of **78.0% — High Risk** at our default `0.34` threshold. Right underneath, we see a **local risk factor bar chart** explaining *why* this specific customer scored high — for example, being at `tenure = 2 months` pushes their risk up by **nearly 24 percentage points** compared to a typical 29-month customer. On the right, the app gives **tailored, human-reviewable actions**, and clearly displays a **disclaimer** that this is a probability estimate, not a guarantee.
>
> **[Optional: Switch preset to 'Low-Risk Profile', click 'Predict Churn Risk', then briefly slide the Decision Threshold slider on the sidebar.]**
>
> Now contrast that with a loyal 2-year DSL customer with security add-ons and autopay — their risk drops dramatically, so we avoid wasting discounts or bothering them. And with the **sidebar threshold slider**, a retention manager can immediately tune sensitivity depending on campaign budget.
>
> **[Briefly click Tab 2: Batch CSV Scoring]**
>
> In **Batch CSV Scoring**, a team can download the template, upload an entire customer list with automatic row-level validation, and export a scored CSV sorted by churn risk — plus Tabs 3 and 4 house all our evaluation and EDA charts in one place."

---

## [6:40 – 7:30] 7. Top Five Business Insights & Recommendations

**[SCREEN: Show `MODEL_EVALUATION_AND_INSIGHTS.md` or Streamlit Tab 4]**

> "To summarize my **top five evidence-based insights and recommended actions**:
>
> 1. **Prioritize by revenue at risk, not probability alone** — churners are 26.5% of accounts but 30.5% of monthly revenue (`\$139k/month`).
> 2. **Upgrade month-to-month customers** — since they churn at **42.7% vs 2.8%** on two-year contracts, A/B test modest 1-year loyalty incentives after month 3.
> 3. **Strengthen 90-day onboarding** — early-tenure (`0–6m`) month-to-month customers churn at **55.2%**, so proactive welcome check-ins and billing walkthroughs matter most right away.
> 4. **Audit Fiber optic value and bundle support** — Fiber customers without security or tech support churn at **55.0%**. Check line reliability first, then pilot bundled support trials.
> 5. **Reduce payment friction & support seniors** — electronic check users churn at **45.3%**, so A/B test a small credit for switching to autopay, and offer priority human support with plain-language billing for senior citizens."

---

## [7:30 – 8:05] 8. Limitations, Responsible Use & Conclusion

**[SCREEN: Return to README.md or Tab 1 disclaimer]**

> "Finally, a few honest **challenges and limitations**. First, **correlation does not prove causation** — just because two-year contracts or Tech Support correlate with lower churn doesn't guarantee that pushing someone into them will *cause* retention. Every intervention should be validated with a controlled **A/B test**.
>
> Second, this dataset is a **cross-sectional snapshot** with no timestamps, usage trends, support-ticket logs, or competitor pricing — adding behavioral signals and retraining on live company data would make it much stronger in production. Third, our cost values (`\$500` FN vs `\$75` FP) are illustrative; finance teams should plug in measured LTV and campaign costs. And finally, **human review is essential** to check for active outages or billing disputes before sending any discount offer.
>
> To wrap up: this project delivers a clean, leakage-free pipeline, honest multi-model evaluation, business-aware threshold tuning, subgroup fairness auditing, and a working interactive app — all documented and reproducible in GitHub. Thank you for watching!"

---

### Quick Recording Checklist
- [ ] Duration between **5 and 10 minutes** (this script reads in ~7.5–8 minutes at a calm pace)
- [ ] Clear audio + screen zoomed to **110–125%**
- [ ] Demonstrated live prediction in the Streamlit app
- [ ] Uploaded to **Google Drive** ("Anyone with the link can view") or **YouTube Unlisted**
- [ ] Added repo link & video link to `README.md`
