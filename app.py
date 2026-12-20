"""Interactive Streamlit Decision Support App for Customer Churn Prediction.

Run from the Task-1 directory:
    python -m streamlit run app.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.config import (
    FIGURES_DIR,
    INTERNET_ADDON_COLS,
    MODEL_COMPARISON_PATH,
    REPORTS_DIR,
)
from src.predict import load_artifacts, predict_customer, validate_and_normalize_input

st.set_page_config(
    page_title="Customer Churn Decision Support System",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Preset customer profiles for quick demonstration
PRESETS = {
    "Custom Input": None,
    "High-Risk Profile (New Fiber + MTM)": {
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
    },
    "Medium-Risk Profile (1yr DSL Customer)": {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "No",
        "tenure": 18,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "DSL",
        "OnlineSecurity": "No",
        "OnlineBackup": "Yes",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "One year",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Mailed check",
        "MonthlyCharges": 60.00,
        "TotalCharges": 1080.00,
    },
    "Low-Risk Profile (Loyal 2yr AutoPay)": {
        "gender": "Male",
        "SeniorCitizen": 0,
        "Partner": "Yes",
        "Dependents": "Yes",
        "tenure": 56,
        "PhoneService": "Yes",
        "MultipleLines": "Yes",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "OnlineBackup": "Yes",
        "DeviceProtection": "Yes",
        "TechSupport": "Yes",
        "StreamingTV": "No",
        "StreamingMovies": "No",
        "Contract": "Two year",
        "PaperlessBilling": "No",
        "PaymentMethod": "Bank transfer (automatic)",
        "MonthlyCharges": 68.40,
        "TotalCharges": 3830.40,
    },
}


@st.cache_resource
def _cached_artifacts():
    return load_artifacts()


def _safe_load_eda_summary() -> dict:
    p = REPORTS_DIR / "eda_summary.json"
    if p.exists():
        with p.open("r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def main() -> None:
    st.title("📊 Intelligent Customer Churn Prediction & Decision Support System")
    st.caption(
        "End-to-end ML workflow on the IBM Telco Customer Churn dataset · "
        "DevTech IT Solution Ability Assessment"
    )

    # Load model & metadata gracefully
    try:
        model, metadata = _cached_artifacts()
    except Exception as exc:
        st.error(f"**Unable to load trained model:** {exc}")
        st.info(
            "Run the following command inside `Task-1` first:\n\n"
            "```bash\npython -m src.data_prep\npython -m src.eda_charts\npython -m src.train\n```"
        )
        st.stop()

    default_f1_t = float(metadata["thresholds"]["best_f1_cv"])
    default_cost_t = float(metadata["thresholds"]["best_cost_cv"])
    best_model_name = metadata["selected_model_name"]
    test_m = metadata["test_metrics_best_f1"]

    # Sidebar
    with st.sidebar:
        st.header("⚙️ Model Controls")
        st.markdown(f"**Active Model:** `{best_model_name}`")
        st.markdown(
            f"**Test ROC-AUC:** `{metadata['test_metrics_default_050']['roc_auc']:.4f}`  \n"
            f"**Test PR-AUC:** `{metadata['test_metrics_default_050']['pr_auc']:.4f}`"
        )
        threshold = st.slider(
            "Decision Threshold",
            min_value=0.10,
            max_value=0.80,
            value=default_f1_t,
            step=0.01,
            help=(
                "Customers with predicted churn probability >= threshold are flagged as "
                "'Likely to Churn'. Lowering threshold catches more churners (higher recall) "
                "but increases false alarms (lower precision)."
            ),
        )
        st.caption(
            f"Balanced F1-optimal default: **{default_f1_t:.2f}** (Rec=74.6%, Prec=56.0%).  \n"
            f"Aggressive cost-optimal: **{default_cost_t:.2f}** (Rec=90.6%, FN=$500 / FP=$75).  \n"
            "Standard cutoff: **0.50** (Rec=51.1%, Prec=67.3%)."
        )
        st.divider()
        st.warning(
            "**Responsible Use Notice**\n\n"
            "Predictions are **probabilistic estimates**, not guarantees. "
            "Observed feature patterns reflect **correlations, not causation**. "
            "Always apply **human review** before contacting customers or issuing discounts."
        )

    tab_single, tab_batch, tab_perf, tab_eda = st.tabs(
        [
            "🎯 Single Customer Prediction",
            "📁 Batch CSV Scoring",
            "📈 Model Performance & Audit",
            "🔍 EDA & Business Insights",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: SINGLE CUSTOMER PREDICTOR
    # ------------------------------------------------------------------
    with tab_single:
        st.subheader("Enter or Load a Customer Profile")
        preset_choice = st.selectbox(
            "Quick Demo Preset (optional)",
            options=list(PRESETS.keys()),
            index=1,
            help="Load a realistic example profile or select 'Custom Input' to edit freely.",
        )
        base = PRESETS[preset_choice] or PRESETS["Medium-Risk Profile (1yr DSL Customer)"]

        with st.form("churn_prediction_form"):
            c1, c2, c3 = st.columns(3)

            with c1:
                st.markdown("##### 👤 Demographics & Lifecycle")
                gender = st.selectbox("Gender", ["Female", "Male"], index=["Female", "Male"].index(base["gender"]))
                senior_label = st.selectbox(
                    "Senior Citizen",
                    ["No (0)", "Yes (1)"],
                    index=1 if base["SeniorCitizen"] == 1 else 0,
                )
                partner = st.selectbox("Partner", ["No", "Yes"], index=["No", "Yes"].index(base["Partner"]))
                dependents = st.selectbox("Dependents", ["No", "Yes"], index=["No", "Yes"].index(base["Dependents"]))
                tenure = st.number_input(
                    "Tenure (months)",
                    min_value=0,
                    max_value=120,
                    value=int(base["tenure"]),
                    step=1,
                )

            with c2:
                st.markdown("##### 💳 Contract & Billing")
                contract_opts = ["Month-to-month", "One year", "Two year"]
                contract = st.selectbox("Contract Type", contract_opts, index=contract_opts.index(base["Contract"]))
                paperless = st.selectbox(
                    "Paperless Billing", ["No", "Yes"], index=["No", "Yes"].index(base["PaperlessBilling"])
                )
                pay_opts = [
                    "Electronic check",
                    "Mailed check",
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                ]
                payment = st.selectbox("Payment Method", pay_opts, index=pay_opts.index(base["PaymentMethod"]))
                monthly = st.number_input(
                    "Monthly Charges ($)",
                    min_value=1.0,
                    max_value=500.0,
                    value=float(base["MonthlyCharges"]),
                    step=0.50,
                    format="%.2f",
                )
                total = st.number_input(
                    "Total Charges ($)",
                    min_value=0.0,
                    max_value=20000.0,
                    value=float(base["TotalCharges"]),
                    step=10.0,
                    format="%.2f",
                )

            with c3:
                st.markdown("##### 📡 Phone & Internet Services")
                phone = st.selectbox("Phone Service", ["No", "Yes"], index=["No", "Yes"].index(base["PhoneService"]))
                multi = st.selectbox("Multiple Lines", ["No", "Yes"], index=["No", "Yes"].index(base["MultipleLines"]))
                inet_opts = ["DSL", "Fiber optic", "No"]
                internet = st.selectbox("Internet Service", inet_opts, index=inet_opts.index(base["InternetService"]))
                sec = st.selectbox("Online Security", ["No", "Yes"], index=["No", "Yes"].index(base["OnlineSecurity"]))
                bkp = st.selectbox("Online Backup", ["No", "Yes"], index=["No", "Yes"].index(base["OnlineBackup"]))
                dev = st.selectbox("Device Protection", ["No", "Yes"], index=["No", "Yes"].index(base["DeviceProtection"]))
                tech = st.selectbox("Tech Support", ["No", "Yes"], index=["No", "Yes"].index(base["TechSupport"]))
                stv = st.selectbox("Streaming TV", ["No", "Yes"], index=["No", "Yes"].index(base["StreamingTV"]))
                smv = st.selectbox("Streaming Movies", ["No", "Yes"], index=["No", "Yes"].index(base["StreamingMovies"]))

            submitted = st.form_submit_button("Predict Churn Risk", type="primary", width="stretch")

        if submitted:
            raw_input = {
                "gender": gender,
                "SeniorCitizen": 1 if "Yes" in senior_label else 0,
                "Partner": partner,
                "Dependents": dependents,
                "tenure": tenure,
                "PhoneService": phone,
                "MultipleLines": multi,
                "InternetService": internet,
                "OnlineSecurity": sec,
                "OnlineBackup": bkp,
                "DeviceProtection": dev,
                "TechSupport": tech,
                "StreamingTV": stv,
                "StreamingMovies": smv,
                "Contract": contract,
                "PaperlessBilling": paperless,
                "PaymentMethod": payment,
                "MonthlyCharges": monthly,
                "TotalCharges": total,
            }

            result = predict_customer(raw_input, model=model, metadata=metadata, threshold=threshold)
            if not result["ok"]:
                for err in result["errors"]:
                    st.error(err)
            else:
                for w in result["warnings"]:
                    st.info(f"ℹ️ **Input adjusted:** {w}")

                st.divider()
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Predicted Class", result["predicted_class"])
                m2.metric("Estimated Churn Probability", f"{result['probability_pct']:.1f}%")
                m3.metric("Risk Tier", result["risk_tier"])
                m4.metric("Threshold Used", f"{result['threshold_used']:.2f}")

                st.progress(min(max(float(result["probability"]), 0.0), 1.0))

                if result["predicted_flag"] == 1:
                    st.error(
                        f"**Flagged as {result['risk_tier']} ({result['probability_pct']:.1f}% estimated probability).** "
                        "Consider human review before outreach."
                    )
                else:
                    st.success(
                        f"**Classified as Likely to Stay ({result['probability_pct']:.1f}% estimated probability).** "
                        "Standard service care recommended."
                    )

                st.caption(f"⚠️ {result['disclaimer']}")

                left, right = st.columns([1.25, 1])
                with left:
                    st.markdown("##### 🔎 Key Factors Driving This Customer's Score")
                    factors = result["local_factors"]
                    if factors:
                        fdf = pd.DataFrame(factors).iloc[::-1]
                        fig, ax = plt.subplots(figsize=(7.2, 3.8))
                        colors = ["#DD6B20" if v > 0 else "#2C7A7B" for v in fdf["impact_pp"]]
                        labels = [f"{r.feature}={r.customer_value}" for r in fdf.itertuples()]
                        ax.barh(labels, fdf["impact_pp"], color=colors)
                        ax.axvline(0, color="#2D3748", linewidth=0.9)
                        ax.set_xlabel("Shift in Churn Probability vs. Typical Customer (pp)")
                        ax.set_title("Local Risk Sensitivity (Orange = Raises Risk | Teal = Lowers Risk)", fontsize=10, fontweight="bold")
                        ax.spines["top"].set_visible(False)
                        ax.spines["right"].set_visible(False)
                        fig.tight_layout()
                        st.pyplot(fig)
                        plt.close(fig)
                    else:
                        st.write("Customer matches the typical baseline profile across all attributes.")

                with right:
                    st.markdown("##### 💡 Suggested Human-Reviewable Actions")
                    for act in result["recommended_actions"]:
                        st.markdown(f"- {act}")

    # ------------------------------------------------------------------
    # TAB 2: BATCH CSV SCORING
    # ------------------------------------------------------------------
    with tab_batch:
        st.subheader("Batch Customer Scoring")
        st.write(
            "Upload a CSV containing customer attributes to score multiple accounts at once. "
            "If `customerID` is present it is preserved in the output."
        )
        template_cols = ["customerID"] + metadata["input_features"]
        template_df = pd.DataFrame(
            [{"customerID": "DEMO-0001", **PRESETS["High-Risk Profile (New Fiber + MTM)"]}]
        )[template_cols]
        st.download_button(
            "⬇️ Download CSV Template",
            data=template_df.to_csv(index=False).encode("utf-8"),
            file_name="churn_scoring_template.csv",
            mime="text/csv",
        )

        uploaded = st.file_uploader("Upload customer CSV", type=["csv"])
        if uploaded is not None:
            try:
                batch_raw = pd.read_csv(uploaded)
                if len(batch_raw) == 0:
                    st.warning("Uploaded CSV is empty.")
                else:
                    required = set(metadata["input_features"])
                    missing = sorted(required - set(batch_raw.columns))
                    if missing:
                        st.error(f"Missing required columns: {missing}")
                    else:
                        ids = (
                            batch_raw["customerID"].astype(str).tolist()
                            if "customerID" in batch_raw.columns
                            else [f"ROW-{i+1}" for i in range(len(batch_raw))]
                        )
                        valid_rows, skipped = [], []
                        for idx, row in batch_raw.iterrows():
                            df_one, errs, _ = validate_and_normalize_input(row.to_dict())
                            if errs:
                                skipped.append((ids[idx], "; ".join(errs)))
                            else:
                                valid_rows.append((ids[idx], df_one))

                        if not valid_rows:
                            st.error("No valid rows could be scored. Please check input values.")
                        else:
                            combined = pd.concat([r[1] for r in valid_rows], ignore_index=True)
                            probs = model.predict_proba(combined)[:, 1]
                            preds = (probs >= threshold).astype(int)
                            out = pd.DataFrame(
                                {
                                    "customerID": [r[0] for r in valid_rows],
                                    "churn_probability": (probs * 100).round(1),
                                    "predicted_class": [
                                        "Likely to Churn" if p == 1 else "Likely to Stay" for p in preds
                                    ],
                                    "risk_tier": [
                                        "High Risk" if p >= 0.60 else ("Medium Risk" if p >= 0.30 else "Low Risk")
                                        for p in probs
                                    ],
                                    "Contract": combined["Contract"],
                                    "tenure": combined["tenure"],
                                    "MonthlyCharges": combined["MonthlyCharges"],
                                }
                            ).sort_values("churn_probability", ascending=False)

                            b1, b2, b3 = st.columns(3)
                            b1.metric("Customers Scored", len(out))
                            b2.metric("Flagged Likely to Churn", int((preds == 1).sum()))
                            b3.metric("High-Risk (>=60%)", int((probs >= 0.60).sum()))

                            if skipped:
                                st.warning(f"Skipped {len(skipped)} invalid row(s): {skipped[:3]}")

                            st.dataframe(out.head(50), width="stretch", hide_index=True)
                            st.download_button(
                                "⬇️ Download Scored CSV",
                                data=out.to_csv(index=False).encode("utf-8"),
                                file_name="churn_predictions_scored.csv",
                                mime="text/csv",
                            )
            except Exception as exc:
                st.error(f"Could not process uploaded file: {exc}")

    # ------------------------------------------------------------------
    # TAB 3: MODEL PERFORMANCE & AUDIT
    # ------------------------------------------------------------------
    with tab_perf:
        st.subheader(f"Selected Final Model: `{best_model_name}`")
        st.write(
            f"Best hyperparameters (5-fold Stratified CV on training set): "
            f"`{json.dumps(metadata['selected_model_params'])}`"
        )
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Test ROC-AUC", f"{test_m['roc_auc']:.4f}")
        c2.metric("Test PR-AUC", f"{test_m['pr_auc']:.4f}")
        c3.metric("Recall @ F1-Opt (0.34)", f"{test_m['recall']:.4f}")
        c4.metric("Precision @ F1-Opt (0.34)", f"{test_m['precision']:.4f}")
        c5.metric("F1 @ F1-Opt (0.34)", f"{test_m['f1']:.4f}")

        if MODEL_COMPARISON_PATH.exists():
            st.markdown("##### Cross-Model Comparison Table")
            comp_df = pd.read_csv(MODEL_COMPARISON_PATH)
            show_cols = [
                "model_name",
                "cv_roc_auc_mean",
                "cv_roc_auc_std",
                "test_roc_auc",
                "test_pr_auc",
                "test_f1",
                "test_recall",
                "test_precision",
                "test_brier",
                "train_test_auc_gap",
            ]
            st.dataframe(comp_df[show_cols], width="stretch", hide_index=True)

        eval_figs = [
            ("Model Comparison", "eval_01_model_comparison.png"),
            ("ROC & Precision-Recall Curves", "eval_02_roc_pr_curves.png"),
            ("Confusion Matrices & Threshold Trade-off", "eval_03_confusion_and_threshold.png"),
            ("Feature Importance & Interpretability", "eval_04_feature_importance.png"),
            ("Overfitting Check & Learning Curve", "eval_05_overfitting_learning_curve.png"),
            ("Subgroup Fairness Audit", "eval_06_fairness_audit.png"),
        ]
        for title, fname in eval_figs:
            p = FIGURES_DIR / fname
            if p.exists():
                st.markdown(f"##### {title}")
                st.image(str(p), width="stretch")

    # ------------------------------------------------------------------
    # TAB 4: EDA & BUSINESS INSIGHTS
    # ------------------------------------------------------------------
    with tab_eda:
        st.subheader("Exploratory Data Analysis & Business Recommendations")
        summary = _safe_load_eda_summary()
        if summary:
            k1, k2, k3 = st.columns(3)
            k1.metric("Dataset Rows", f"{summary['n_rows']:,}")
            k2.metric("Overall Churn Rate", f"{summary['overall_churn_rate_pct']:.1f}%")
            k3.metric(
                "Churned Monthly Revenue",
                f"${summary['avg_revenue_at_risk_monthly_usd']:,.0f} ({summary['revenue_churn_share_pct']:.1f}% MRR)",
            )

        eda_figs = [
            ("Target Class Distribution", "eda_01_target_distribution.png"),
            ("Numerical Feature Distributions", "eda_02_numerical_distributions.png"),
            ("Core Categorical Drivers", "eda_03_core_categorical_drivers.png"),
            ("Service Add-ons & Demographics Gap", "eda_04_service_addons_dumbbell.png"),
            ("High-Risk Segment Heatmaps", "eda_05_segment_heatmaps.png"),
            ("Tenure vs Monthly Charges & Correlations", "eda_06_scatter_and_correlation.png"),
        ]
        for title, fname in eda_figs:
            p = FIGURES_DIR / fname
            if p.exists():
                st.markdown(f"##### {title}")
                st.image(str(p), width="stretch")

        st.info(
            "**Important:** All EDA and model findings reflect **statistical associations "
            "(correlation), not causation**. Business retention offers should be validated "
            "with controlled A/B tests and human oversight."
        )


if __name__ == "__main__":
    main()
