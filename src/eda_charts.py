"""Generate publication-quality EDA visualizations and quantitative segment stats.

Saves all figures to reports/figures/ and writes reports/eda_summary.json so
notebooks, markdown reports, and the UI all reference identical verified numbers.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for reliable script execution
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import CLEAN_DATA_PATH, FIGURES_DIR, REPORTS_DIR, TARGET_COL
from src.data_prep import run_data_prep

# Consistent accessible color palette
PALETTE_CHURN = {"No": "#2B6CB0", "Yes": "#DD6B20"}
COLOR_STAY = "#2B6CB0"
COLOR_CHURN = "#DD6B20"
COLOR_ACCENT = "#2C7A7B"
COLOR_NEUTRAL = "#4A5568"

sns.set_theme(style="whitegrid", font_scale=1.0)
plt.rcParams.update(
    {
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 140,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
    }
)


def _churn_rate_table(df: pd.DataFrame, col: str) -> pd.DataFrame:
    grp = (
        df.groupby(col, observed=False)["churn_flag"]
        .agg(total="count", churned="sum", churn_rate="mean")
        .reset_index()
    )
    grp["churn_pct"] = (grp["churn_rate"] * 100).round(2)
    return grp


def run_eda(
    clean_path: Path = CLEAN_DATA_PATH,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Run EDA analysis, save charts, and return verified summary stats."""
    if not clean_path.exists():
        df, _ = run_data_prep()
    else:
        df = pd.read_csv(clean_path)

    figures_dir.mkdir(parents=True, exist_ok=True)
    df = df.copy()
    df["churn_flag"] = (df[TARGET_COL] == "Yes").astype(int)
    df["SeniorLabel"] = df["SeniorCitizen"].map({0: "Non-Senior", 1: "Senior"})
    df["tenure_group"] = pd.cut(
        df["tenure"],
        bins=[-1, 6, 12, 24, 48, 72],
        labels=["0-6m", "7-12m", "13-24m", "25-48m", "49-72m"],
    )
    overall_churn_rate = df["churn_flag"].mean()

    # ------------------------------------------------------------------
    # Figure 1: Target Class Distribution
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    counts = df[TARGET_COL].value_counts().reindex(["No", "Yes"])
    bars = axes[0].bar(
        ["Retained (No)", "Churned (Yes)"],
        counts.values,
        color=[COLOR_STAY, COLOR_CHURN],
        width=0.58,
        edgecolor="white",
    )
    axes[0].set_title("Customer Churn Count Distribution", fontweight="bold", pad=12)
    axes[0].set_ylabel("Number of Customers")
    for bar, val in zip(bars, counts.values):
        pct = val / len(df) * 100
        axes[0].text(
            bar.get_x() + bar.get_width() / 2,
            val + 110,
            f"{val:,}\n({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    axes[0].set_ylim(0, counts.max() * 1.22)

    axes[1].pie(
        counts.values,
        labels=["Retained (73.5%)", "Churned (26.5%)"],
        colors=[COLOR_STAY, COLOR_CHURN],
        startangle=90,
        explode=(0, 0.06),
        wedgeprops={"edgecolor": "white", "linewidth": 2},
        textprops={"fontsize": 10.5, "fontweight": "bold"},
    )
    axes[1].set_title(
        "Class Imbalance Ratio (~2.77 : 1)", fontweight="bold", pad=12
    )
    fig.suptitle(
        "Target Variable Overview — IBM Telco Customer Churn (N = 7,043)",
        fontsize=13,
        fontweight="bold",
        y=1.03,
    )
    fig.savefig(figures_dir / "eda_01_target_distribution.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Numerical Distributions by Churn (Tenure, Monthly, Total)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    num_specs = [
        ("tenure", "Tenure (Months)"),
        ("MonthlyCharges", "Monthly Charges ($)"),
        ("TotalCharges", "Total Charges ($)"),
    ]
    for ax, (col, label) in zip(axes, num_specs):
        sns.kdeplot(
            data=df,
            x=col,
            hue=TARGET_COL,
            hue_order=["No", "Yes"],
            palette=PALETTE_CHURN,
            fill=True,
            common_norm=False,
            alpha=0.35,
            linewidth=2,
            ax=ax,
        )
        med_no = df.loc[df[TARGET_COL] == "No", col].median()
        med_yes = df.loc[df[TARGET_COL] == "Yes", col].median()
        ax.axvline(med_no, color=COLOR_STAY, linestyle="--", linewidth=1.3, alpha=0.8)
        ax.axvline(med_yes, color=COLOR_CHURN, linestyle="--", linewidth=1.3, alpha=0.8)
        ax.set_title(
            f"{label}\nMedian: Stay={med_no:,.1f} | Churn={med_yes:,.1f}",
            fontweight="bold",
            fontsize=10.5,
        )
        ax.set_xlabel(label)
        ax.set_ylabel("Density")
    fig.suptitle(
        "Numerical Feature Distributions by Churn Status (Dashed = Group Median)",
        fontsize=13,
        fontweight="bold",
        y=1.03,
    )
    fig.savefig(figures_dir / "eda_02_numerical_distributions.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3: Key Categorical Drivers (Churn Rate %)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9))
    cat_specs = [
        ("Contract", "Contract Type", ["Month-to-month", "One year", "Two year"]),
        (
            "PaymentMethod",
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)",
            ],
        ),
        ("InternetService", "Internet Service Type", ["Fiber optic", "DSL", "No"]),
        ("tenure_group", "Tenure Cohort", ["0-6m", "7-12m", "13-24m", "25-48m", "49-72m"]),
    ]
    for ax, (col, title, order) in zip(axes.flat, cat_specs):
        tbl = _churn_rate_table(df, col).set_index(col).reindex(order).reset_index()
        colors = [
            COLOR_CHURN if r >= overall_churn_rate * 100 else COLOR_STAY
            for r in tbl["churn_pct"]
        ]
        x_pos = np.arange(len(tbl))
        bars = ax.bar(x_pos, tbl["churn_pct"], color=colors, width=0.62)
        ax.axhline(
            overall_churn_rate * 100,
            color=COLOR_NEUTRAL,
            linestyle="--",
            linewidth=1.2,
            label=f"Overall Avg ({overall_churn_rate*100:.1f}%)",
        )
        ax.set_xticks(x_pos)
        ax.set_xticklabels(
            [str(x).replace(" (automatic)", "\n(auto)") for x in tbl[col]],
            fontsize=9.5,
        )
        ax.set_ylabel("Churn Rate (%)")
        ax.set_title(f"Churn Rate by {title}", fontweight="bold", pad=10)
        ax.set_ylim(0, max(tbl["churn_pct"].max() * 1.25, 35))
        ax.legend(loc="upper right", frameon=True, fontsize=8.5)
        for bar, pct, n in zip(bars, tbl["churn_pct"], tbl["total"]):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                pct + 1.0,
                f"{pct:.1f}%\n(n={n:,})",
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
            )
    fig.suptitle(
        "Churn Rates Across Core Business Drivers (Orange = Above Overall Average)",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(figures_dir / "eda_03_core_categorical_drivers.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 4: Service Add-ons (Internet Subscribers Only) & Demographics
    # Note: Internet add-ons are compared strictly among internet subscribers
    # to avoid Simpson's paradox from pooling phone-only (7.4% churn) users.
    # ------------------------------------------------------------------
    raw_df = pd.read_csv(Path(__file__).resolve().parent.parent / "data" / "raw" / "WA_Fn-UseC_-Telco-Customer-Churn.csv")
    raw_df["churn_flag"] = (raw_df[TARGET_COL] == "Yes").astype(int)
    inet_df = raw_df[raw_df["InternetService"] != "No"]

    internet_addon_list = [
        "OnlineSecurity",
        "TechSupport",
        "OnlineBackup",
        "DeviceProtection",
        "StreamingTV",
        "StreamingMovies",
    ]
    demo_list = [
        "PaperlessBilling",
        "Partner",
        "Dependents",
        "SeniorLabel",
    ]
    rows = []
    for c in internet_addon_list:
        r_no = inet_df.loc[inet_df[c] == "No", "churn_flag"].mean() * 100
        r_yes = inet_df.loc[inet_df[c] == "Yes", "churn_flag"].mean() * 100
        rows.append({"Feature": f"{c} (inet)", "No": r_no, "Yes": r_yes, "Diff": r_yes - r_no})
    for c in demo_list:
        if c == "SeniorLabel":
            r_no = df.loc[df[c] == "Non-Senior", "churn_flag"].mean() * 100
            r_yes = df.loc[df[c] == "Senior", "churn_flag"].mean() * 100
            rows.append({"Feature": "SeniorCitizen (all)", "No": r_no, "Yes": r_yes, "Diff": r_yes - r_no})
        else:
            r_no = df.loc[df[c] == "No", "churn_flag"].mean() * 100
            r_yes = df.loc[df[c] == "Yes", "churn_flag"].mean() * 100
            rows.append({"Feature": f"{c} (all)", "No": r_no, "Yes": r_yes, "Diff": r_yes - r_no})
    addon_df = pd.DataFrame(rows).sort_values("Diff", ascending=True)

    fig, ax = plt.subplots(figsize=(11, 6.2))
    y_pos = np.arange(len(addon_df))
    for idx, (_, r) in enumerate(addon_df.iterrows()):
        ax.plot([r["No"], r["Yes"]], [idx, idx], color="#A0AEC0", linewidth=2.2, zorder=1)
    ax.scatter(addon_df["No"], y_pos, color=COLOR_STAY, s=110, label="No (or Non-Senior)", zorder=3)
    ax.scatter(addon_df["Yes"], y_pos, color=COLOR_CHURN, s=110, label="Yes (or Senior)", zorder=3)
    for idx, (_, r) in enumerate(addon_df.iterrows()):
        ax.text(
            max(r["No"], r["Yes"]) + 1.0,
            idx,
            f"{r['Diff']:+.1f} pp",
            va="center",
            fontsize=9,
            fontweight="bold",
            color=COLOR_CHURN if r["Diff"] > 0 else COLOR_ACCENT,
        )
    ax.set_yticks(y_pos)
    ax.set_yticklabels(addon_df["Feature"], fontsize=9.8)
    ax.axvline(
        overall_churn_rate * 100,
        color=COLOR_NEUTRAL,
        linestyle="--",
        linewidth=1.1,
        label=f"Overall Avg ({overall_churn_rate*100:.1f}%)",
    )
    ax.set_xlabel("Churn Rate (%)")
    ax.set_title(
        "Churn Gap: 'Yes' vs 'No' — Add-ons Restricted to Internet Subscribers (n=5,517) to Avoid Confounding",
        fontweight="bold",
        fontsize=11,
        pad=32,
    )
    ax.set_xlim(8, 52)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=True)
    fig.savefig(figures_dir / "eda_04_service_addons_dumbbell.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 5: Segment Heatmaps (Contract x Tenure, Internet x TechSupport)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.2))
    piv1 = (
        df.pivot_table(
            values="churn_flag",
            index="Contract",
            columns="tenure_group",
            aggfunc="mean",
            observed=False,
        )
        .reindex(["Month-to-month", "One year", "Two year"])
        * 100
    )
    sns.heatmap(
        piv1,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        vmin=0,
        vmax=65,
        linewidths=0.6,
        cbar_kws={"label": "Churn Rate (%)"},
        ax=axes[0],
    )
    axes[0].set_title("Churn Rate (%) — Contract × Tenure Cohort", fontweight="bold", pad=10)
    axes[0].set_xlabel("Tenure Cohort")
    axes[0].set_ylabel("Contract Type")

    piv2 = (
        df.pivot_table(
            values="churn_flag",
            index="InternetService",
            columns="PaymentMethod",
            aggfunc="mean",
            observed=False,
        )
        .reindex(["Fiber optic", "DSL", "No"])
        * 100
    )
    piv2.columns = [c.replace(" (automatic)", "\n(auto)") for c in piv2.columns]
    sns.heatmap(
        piv2,
        annot=True,
        fmt=".1f",
        cmap="YlOrRd",
        vmin=0,
        vmax=65,
        linewidths=0.6,
        cbar_kws={"label": "Churn Rate (%)"},
        ax=axes[1],
    )
    axes[1].set_title("Churn Rate (%) — Internet Service × Payment Method", fontweight="bold", pad=10)
    axes[1].set_xlabel("Payment Method")
    axes[1].set_ylabel("Internet Service")
    fig.suptitle(
        "High-Risk Customer Segment Interactions",
        fontsize=13.5,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    fig.savefig(figures_dir / "eda_05_segment_heatmaps.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 6: Monthly Charges vs Tenure + Correlation Matrix
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.2))
    sample = df.sample(n=min(2000, len(df)), random_state=42)
    for label, color in [("No", COLOR_STAY), ("Yes", COLOR_CHURN)]:
        sub = sample[sample[TARGET_COL] == label]
        axes[0].scatter(
            sub["tenure"],
            sub["MonthlyCharges"],
            alpha=0.35,
            s=18,
            color=color,
            label=f"Churn = {label}",
        )
    axes[0].set_title("Tenure vs Monthly Charges (n=2,000 sample)", fontweight="bold", pad=10)
    axes[0].set_xlabel("Tenure (Months)")
    axes[0].set_ylabel("Monthly Charges ($)")
    axes[0].legend(frameon=True)

    corr_df = pd.DataFrame(
        {
            "tenure": df["tenure"],
            "MonthlyCharges": df["MonthlyCharges"],
            "TotalCharges": df["TotalCharges"],
            "SeniorCitizen": df["SeniorCitizen"],
            "PaperlessBilling": (df["PaperlessBilling"] == "Yes").astype(int),
            "Partner": (df["Partner"] == "Yes").astype(int),
            "Dependents": (df["Dependents"] == "Yes").astype(int),
            "AutoPay": df["PaymentMethod"].str.contains("automatic").astype(int),
            "TwoYrContract": (df["Contract"] == "Two year").astype(int),
            "FiberOptic": (df["InternetService"] == "Fiber optic").astype(int),
            "Churn": df["churn_flag"],
        }
    )
    corr = corr_df.corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        vmin=-0.85,
        vmax=0.85,
        center=0,
        linewidths=0.5,
        annot_kws={"size": 7.5},
        ax=axes[1],
    )
    axes[1].set_title("Point-Biserial / Pearson Correlation Matrix", fontweight="bold", pad=10)
    fig.suptitle(
        "Joint Relationships & Correlations with Churn (Correlation ≠ Causation)",
        fontsize=13,
        fontweight="bold",
        y=1.03,
    )
    fig.tight_layout()
    fig.savefig(figures_dir / "eda_06_scatter_and_correlation.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Gather verified summary statistics
    # ------------------------------------------------------------------
    fiber_no_sec = df[
        (df["InternetService"] == "Fiber optic")
        & (df["OnlineSecurity"] == "No")
        & (df["TechSupport"] == "No")
    ]
    mtm_early = df[(df["Contract"] == "Month-to-month") & (df["tenure"] <= 6)]
    summary: dict[str, Any] = {
        "n_rows": int(len(df)),
        "overall_churn_rate_pct": round(overall_churn_rate * 100, 2),
        "monthly_charges_median_stay": round(float(df.loc[df[TARGET_COL] == "No", "MonthlyCharges"].median()), 2),
        "monthly_charges_median_churn": round(float(df.loc[df[TARGET_COL] == "Yes", "MonthlyCharges"].median()), 2),
        "tenure_median_stay": round(float(df.loc[df[TARGET_COL] == "No", "tenure"].median()), 1),
        "tenure_median_churn": round(float(df.loc[df[TARGET_COL] == "Yes", "tenure"].median()), 1),
        "contract_churn": _churn_rate_table(df, "Contract").to_dict(orient="records"),
        "payment_churn": _churn_rate_table(df, "PaymentMethod").to_dict(orient="records"),
        "internet_churn": _churn_rate_table(df, "InternetService").to_dict(orient="records"),
        "tenure_group_churn": _churn_rate_table(df, "tenure_group").to_dict(orient="records"),
        "senior_churn": _churn_rate_table(df, "SeniorLabel").to_dict(orient="records"),
        "gender_churn": _churn_rate_table(df, "gender").to_dict(orient="records"),
        "high_risk_segments": {
            "mtm_tenure_0_6m": {
                "count": int(len(mtm_early)),
                "churn_pct": round(float(mtm_early["churn_flag"].mean() * 100), 2),
            },
            "fiber_no_security_no_support": {
                "count": int(len(fiber_no_sec)),
                "churn_pct": round(float(fiber_no_sec["churn_flag"].mean() * 100), 2),
            },
        },
        "avg_revenue_at_risk_monthly_usd": round(
            float(df.loc[df[TARGET_COL] == "Yes", "MonthlyCharges"].sum()), 2
        ),
        "total_monthly_revenue_usd": round(float(df["MonthlyCharges"].sum()), 2),
        "revenue_churn_share_pct": round(
            float(
                df.loc[df[TARGET_COL] == "Yes", "MonthlyCharges"].sum()
                / df["MonthlyCharges"].sum()
                * 100
            ),
            2,
        ),
    }
    summary_path = REPORTS_DIR / "eda_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, default=str)

    return summary


if __name__ == "__main__":
    stats = run_eda()
    print("EDA figures generated successfully!")
    print(f"Overall churn rate: {stats['overall_churn_rate_pct']}%")
    print(
        f"Monthly revenue lost to churners: ${stats['avg_revenue_at_risk_monthly_usd']:,.2f} "
        f"({stats['revenue_churn_share_pct']}% of total MRR)"
    )
    print(f"High-risk segment — MTM + 0-6m tenure: {stats['high_risk_segments']['mtm_tenure_0_6m']}")
    print(
        "High-risk segment — Fiber + No Security/Support: "
        f"{stats['high_risk_segments']['fiber_no_security_no_support']}"
    )
