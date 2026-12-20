"""Reproducible training, CV comparison, tuning, evaluation, and fairness audit.

Key rigor practices enforced here:
- Stratified 80/20 train/test split (test set strictly held out).
- Feature engineering & scaling wrapped inside sklearn Pipelines (zero leakage).
- Ablation check comparing baseline features vs. engineered features on CV.
- Hyperparameter tuning via StratifiedKFold CV ONLY on training data.
- Probability threshold selection performed on out-of-fold CV predictions ONLY.
- Overfitting checks via train vs. CV vs. test gaps + learning curve.
- Model-agnostic permutation importance + odds ratio / coefficient analysis.
- Subgroup fairness audit across gender, SeniorCitizen, and Contract.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_predict,
    cross_validate,
    learning_curve,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    ARTIFACTS_DIR,
    CLASSIFICATION_REPORT_PATH,
    CLEAN_DATA_PATH,
    CV_FOLDS,
    DEFAULT_COST_FN,
    DEFAULT_COST_FP,
    FAIRNESS_AUDIT_PATH,
    FEATURE_IMPORTANCE_PATH,
    FIGURES_DIR,
    ID_COL,
    METADATA_PATH,
    MODEL_COMPARISON_PATH,
    MODEL_PATH,
    RANDOM_STATE,
    TARGET_COL,
    TEST_SIZE,
)
from src.data_prep import run_data_prep
from src.features import TelcoFeatureEngineer, build_preprocessor

COLOR_STAY = "#2B6CB0"
COLOR_CHURN = "#DD6B20"
COLOR_ACCENT = "#2C7A7B"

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


def _compute_metrics(y_true: np.ndarray, y_proba: np.ndarray, threshold: float = 0.5) -> dict[str, Any]:
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "threshold": round(float(threshold), 3),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_proba)), 4),
        "pr_auc": round(float(average_precision_score(y_true, y_proba)), 4),
        "brier_score": round(float(brier_score_loss(y_true, y_proba)), 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "expected_cost_usd": round(float(fn * DEFAULT_COST_FN + fp * DEFAULT_COST_FP), 2),
    }


def _make_pipeline(estimator, use_engineered: bool = True, scale_numeric: bool = True) -> Pipeline:
    steps = []
    if use_engineered:
        steps.append(("feature_engineer", TelcoFeatureEngineer()))
    steps.append(("preprocess", build_preprocessor(use_engineered_features=use_engineered, scale_numeric=scale_numeric)))
    steps.append(("model", estimator))
    return Pipeline(steps)


def run_ablation_check(X_train: pd.DataFrame, y_train: np.ndarray, cv: StratifiedKFold) -> dict[str, Any]:
    """Compare raw baseline features vs. engineered features on CV."""
    base_pipe = _make_pipeline(
        LogisticRegression(C=1.0, max_iter=2000, random_state=RANDOM_STATE),
        use_engineered=False,
        scale_numeric=True,
    )
    eng_pipe = _make_pipeline(
        LogisticRegression(C=1.0, max_iter=2000, random_state=RANDOM_STATE),
        use_engineered=True,
        scale_numeric=True,
    )
    scoring = {"roc_auc": "roc_auc", "f1": "f1", "pr_auc": "average_precision"}
    res_base = cross_validate(base_pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
    res_eng = cross_validate(eng_pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1)
    return {
        "baseline_features": {
            "cv_roc_auc_mean": round(float(res_base["test_roc_auc"].mean()), 4),
            "cv_f1_mean": round(float(res_base["test_f1"].mean()), 4),
            "cv_pr_auc_mean": round(float(res_base["test_pr_auc"].mean()), 4),
        },
        "engineered_features": {
            "cv_roc_auc_mean": round(float(res_eng["test_roc_auc"].mean()), 4),
            "cv_f1_mean": round(float(res_eng["test_f1"].mean()), 4),
            "cv_pr_auc_mean": round(float(res_eng["test_pr_auc"].mean()), 4),
        },
        "delta_roc_auc": round(float(res_eng["test_roc_auc"].mean() - res_base["test_roc_auc"].mean()), 4),
        "delta_f1": round(float(res_eng["test_f1"].mean() - res_base["test_f1"].mean()), 4),
    }


def _find_optimal_thresholds(y_true: np.ndarray, oof_proba: np.ndarray) -> dict[str, Any]:
    """Select F1-optimal and business-cost-optimal thresholds using CV OOF probs."""
    thresholds = np.linspace(0.10, 0.80, 71)
    rows = []
    for t in thresholds:
        y_pred = (oof_proba >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        cost = fn * DEFAULT_COST_FN + fp * DEFAULT_COST_FP
        rows.append(
            {
                "threshold": float(t),
                "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                "recall": float(recall_score(y_true, y_pred, zero_division=0)),
                "f1": float(f1_score(y_true, y_pred, zero_division=0)),
                "cost": float(cost),
            }
        )
    curve_df = pd.DataFrame(rows)
    best_f1_row = curve_df.loc[curve_df["f1"].idxmax()]
    best_cost_row = curve_df.loc[curve_df["cost"].idxmin()]
    return {
        "curve": curve_df,
        "best_f1_threshold": round(float(best_f1_row["threshold"]), 2),
        "best_f1_cv": round(float(best_f1_row["f1"]), 4),
        "best_cost_threshold": round(float(best_cost_row["threshold"]), 2),
        "best_cost_cv_usd": round(float(best_cost_row["cost"]), 2),
        "cost_assumption": {"fn_usd": DEFAULT_COST_FN, "fp_usd": DEFAULT_COST_FP},
    }


def _extract_model_coefficients(pipeline: Pipeline) -> pd.DataFrame | None:
    """Extract Logistic Regression coefficients & odds ratios if applicable."""
    model = pipeline.named_steps["model"]
    if not hasattr(model, "coef_"):
        return None
    pre = pipeline.named_steps["preprocess"]
    names = [n.replace("num__", "").replace("cat__", "") for n in pre.get_feature_names_out()]
    coefs = model.coef_.ravel()
    df = pd.DataFrame(
        {
            "encoded_feature": names,
            "coefficient": np.round(coefs, 4),
            "odds_ratio": np.round(np.exp(coefs), 4),
            "abs_coef": np.abs(coefs),
        }
    ).sort_values("abs_coef", ascending=False)
    return df


def _fairness_slice_audit(
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    y_proba: np.ndarray,
    threshold: float,
) -> pd.DataFrame:
    """Evaluate performance parity across key demographic & business slices."""
    y_pred = (y_proba >= threshold).astype(int)
    rows = []
    slices = [
        ("gender", X_test["gender"]),
        ("SeniorCitizen", X_test["SeniorCitizen"].map({0: "Non-Senior (0)", 1: "Senior (1)"})),
        ("Contract", X_test["Contract"]),
    ]
    for group_col, series in slices:
        for val in sorted(series.unique()):
            mask = (series == val).values
            if mask.sum() < 10:
                continue
            yt, yp, ypr = y_test[mask], y_pred[mask], y_proba[mask]
            tn, fp, fn, tp = confusion_matrix(yt, yp, labels=[0, 1]).ravel()
            fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
            auc = roc_auc_score(yt, ypr) if len(np.unique(yt)) == 2 else np.nan
            rows.append(
                {
                    "group": group_col,
                    "subgroup": str(val),
                    "n_samples": int(mask.sum()),
                    "actual_churn_rate": round(float(yt.mean()), 4),
                    "predicted_positive_rate": round(float(yp.mean()), 4),
                    "precision": round(float(precision_score(yt, yp, zero_division=0)), 4),
                    "recall_tpr": round(float(recall_score(yt, yp, zero_division=0)), 4),
                    "fpr": round(float(fpr), 4),
                    "f1": round(float(f1_score(yt, yp, zero_division=0)), 4),
                    "roc_auc": round(float(auc), 4) if not np.isnan(auc) else None,
                }
            )
    return pd.DataFrame(rows)


def _generate_evaluation_figures(
    comparison_df: pd.DataFrame,
    fitted_models: dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    best_name: str,
    threshold_info: dict[str, Any],
    perm_imp_df: pd.DataFrame,
    coef_df: pd.DataFrame | None,
    fairness_df: pd.DataFrame,
    cv: StratifiedKFold,
) -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    best_pipe = fitted_models[best_name]
    best_proba = best_pipe.predict_proba(X_test)[:, 1]
    opt_thresh = threshold_info["best_cost_threshold"]

    # 1. Model Comparison Bar Chart (Test Metrics + CV ROC-AUC)
    fig, ax = plt.subplots(figsize=(12, 5.5))
    plot_df = comparison_df.sort_values("cv_roc_auc_mean", ascending=False)
    x = np.arange(len(plot_df))
    w = 0.2
    metrics = [
        ("cv_roc_auc_mean", "CV ROC-AUC", "#1A365D"),
        ("test_roc_auc", "Test ROC-AUC", "#2B6CB0"),
        ("test_pr_auc", "Test PR-AUC", "#2C7A7B"),
        ("test_f1", "Test F1 (t=0.5)", "#DD6B20"),
    ]
    for i, (col, lbl, color) in enumerate(metrics):
        vals = plot_df[col].values
        bars = ax.bar(x + (i - 1.5) * w, vals, width=w, label=lbl, color=color)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["model_name"], rotation=14, ha="right", fontsize=9.5)
    ax.set_ylim(0.35, 1.03)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison: 5-Fold Stratified CV & Held-Out Test Metrics", fontweight="bold", pad=12)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.01), frameon=True, fontsize=9)
    fig.savefig(FIGURES_DIR / "eval_01_model_comparison.png")
    plt.close(fig)

    # 2. ROC & Precision-Recall Curves
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    cmap = plt.get_cmap("tab10")
    for idx, (name, pipe) in enumerate(fitted_models.items()):
        lw = 2.6 if name == best_name else 1.5
        alpha = 1.0 if name == best_name else 0.78
        RocCurveDisplay.from_estimator(
            pipe, X_test, y_test, name=name, ax=axes[0], color=cmap(idx), linewidth=lw, alpha=alpha
        )
        PrecisionRecallDisplay.from_estimator(
            pipe, X_test, y_test, name=name, ax=axes[1], color=cmap(idx), linewidth=lw, alpha=alpha
        )
    axes[0].plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1.1, label="Random Baseline")
    axes[0].set_title("ROC Curves (Held-Out Test Set)", fontweight="bold")
    axes[0].legend(fontsize=8, loc="lower right")
    baseline_pr = y_test.mean()
    axes[1].axhline(baseline_pr, linestyle="--", color="gray", linewidth=1.1, label=f"No-Skill ({baseline_pr:.2f})")
    axes[1].set_title("Precision-Recall Curves (Imbalanced View)", fontweight="bold")
    axes[1].legend(fontsize=8, loc="lower left")
    fig.suptitle(f"Discrimination Curves — Selected Final Model: {best_name}", fontsize=13, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eval_02_roc_pr_curves.png")
    plt.close(fig)

    # 3. Confusion Matrices (t=0.5 vs Business-Optimal) + Threshold Trade-off Curve
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.7))
    for ax, thresh, subtitle in [
        (axes[0], 0.50, "Default Threshold (0.50)"),
        (axes[1], opt_thresh, f"Business Cost-Optimal ({opt_thresh:.2f})"),
    ]:
        cm = confusion_matrix(y_test, (best_proba >= thresh).astype(int))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            xticklabels=["Pred: Stay", "Pred: Churn"],
            yticklabels=["Actual: Stay", "Actual: Churn"],
            annot_kws={"size": 12, "fontweight": "bold"},
            ax=ax,
        )
        m = _compute_metrics(y_test, best_proba, thresh)
        ax.set_title(
            f"{subtitle}\nRec={m['recall']:.2f} | Prec={m['precision']:.2f} | F1={m['f1']:.2f} | Cost=${m['expected_cost_usd']:,.0f}",
            fontweight="bold",
            fontsize=9.8,
        )

    curve = threshold_info["curve"]
    axes[2].plot(curve["threshold"], curve["precision"], label="Precision", color=COLOR_STAY, linewidth=2)
    axes[2].plot(curve["threshold"], curve["recall"], label="Recall", color=COLOR_CHURN, linewidth=2)
    axes[2].plot(curve["threshold"], curve["f1"], label="F1-Score", color=COLOR_ACCENT, linewidth=2.2)
    axes[2].axvline(0.50, color="gray", linestyle=":", linewidth=1.3, label="Default (0.50)")
    axes[2].axvline(opt_thresh, color="#9B2C2C", linestyle="--", linewidth=1.5, label=f"Cost-Opt ({opt_thresh:.2f})")
    axes[2].set_title(f"CV OOF Threshold Trade-off\n(FN=USD {DEFAULT_COST_FN:.0f}, FP=USD {DEFAULT_COST_FP:.0f})", fontweight="bold", fontsize=9.8)
    axes[2].set_xlabel("Decision Threshold")
    axes[2].set_ylabel("Metric Value")
    axes[2].legend(fontsize=8, loc="best")
    fig.suptitle(f"Decision Threshold & Confusion Matrix Analysis — {best_name}", fontsize=13, fontweight="bold", y=1.04)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eval_03_confusion_and_threshold.png")
    plt.close(fig)

    # 4. Feature Importance (Permutation Importance + Model Coefficients if linear)
    if coef_df is not None:
        fig, axes = plt.subplots(1, 2, figsize=(15, 6.2))
        top_perm = perm_imp_df.head(15).sort_values("importance_mean", ascending=True)
        axes[0].barh(top_perm["feature"], top_perm["importance_mean"], xerr=top_perm["importance_std"], color=COLOR_STAY, alpha=0.9)
        axes[0].set_title("Permutation Importance on Test Set\n(ROC-AUC Drop When Shuffled)", fontweight="bold")
        axes[0].set_xlabel("Mean ROC-AUC Decrease")

        top_coef = coef_df.head(16).sort_values("coefficient", ascending=True)
        colors = [COLOR_CHURN if v > 0 else COLOR_ACCENT for v in top_coef["coefficient"]]
        axes[1].barh(top_coef["encoded_feature"], top_coef["coefficient"], color=colors)
        axes[1].axvline(0, color="black", linewidth=0.9)
        axes[1].set_title("Standardized Logistic Coefficients\n(Orange = Higher Churn Odds | Teal = Lower)", fontweight="bold")
        axes[1].set_xlabel("Log-Odds Coefficient")
    else:
        fig, ax = plt.subplots(figsize=(9.5, 6))
        top_perm = perm_imp_df.head(16).sort_values("importance_mean", ascending=True)
        ax.barh(top_perm["feature"], top_perm["importance_mean"], xerr=top_perm["importance_std"], color=COLOR_STAY, alpha=0.9)
        ax.set_title(f"Permutation Importance on Test Set — {best_name}\n(ROC-AUC Drop When Shuffled)", fontweight="bold")
        ax.set_xlabel("Mean ROC-AUC Decrease")
    fig.suptitle(f"Model Interpretability — {best_name}", fontsize=13.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eval_04_feature_importance.png")
    plt.close(fig)

    # 5. Overfitting Diagnostics: Train vs Test Gap + Learning Curve
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5))
    plot_gap = comparison_df.sort_values("train_test_auc_gap", ascending=True)
    y_pos = np.arange(len(plot_gap))
    axes[0].barh(y_pos, plot_gap["train_test_auc_gap"], color=[COLOR_CHURN if g > 0.05 else COLOR_ACCENT for g in plot_gap["train_test_auc_gap"]])
    axes[0].axvline(0.05, color="#9B2C2C", linestyle="--", linewidth=1.2, label="0.05 Overfit Watch Threshold")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(plot_gap["model_name"], fontsize=9)
    axes[0].set_xlabel("Train ROC-AUC minus Test ROC-AUC")
    axes[0].set_title("Overfitting Check: Train–Test AUC Gap", fontweight="bold")
    axes[0].legend(fontsize=8.5, loc="lower right")

    train_sizes, tr_scores, val_scores = learning_curve(
        best_pipe,
        X_train,
        y_train,
        cv=cv,
        scoring="roc_auc",
        train_sizes=np.linspace(0.15, 1.0, 7),
        n_jobs=1,
    )
    tr_mean, tr_std = tr_scores.mean(axis=1), tr_scores.std(axis=1)
    va_mean, va_std = val_scores.mean(axis=1), val_scores.std(axis=1)
    axes[1].plot(train_sizes, tr_mean, "o-", color=COLOR_CHURN, label="Train ROC-AUC")
    axes[1].fill_between(train_sizes, tr_mean - tr_std, tr_mean + tr_std, color=COLOR_CHURN, alpha=0.15)
    axes[1].plot(train_sizes, va_mean, "o-", color=COLOR_STAY, label="5-Fold CV ROC-AUC")
    axes[1].fill_between(train_sizes, va_mean - va_std, va_mean + va_std, color=COLOR_STAY, alpha=0.15)
    axes[1].set_title(f"Learning Curve — {best_name}", fontweight="bold")
    axes[1].set_xlabel("Training Set Size (Customers)")
    axes[1].set_ylabel("ROC-AUC")
    axes[1].set_ylim(0.75, 0.95)
    axes[1].legend(loc="lower right")
    fig.suptitle("Generalization & Overfitting Diagnostics", fontsize=13.5, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eval_05_overfitting_learning_curve.png")
    plt.close(fig)

    # 6. Fairness / Subgroup Slice Audit
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    demo_df = fairness_df[fairness_df["group"].isin(["gender", "SeniorCitizen"])].copy()
    demo_df["label"] = demo_df["group"] + ": " + demo_df["subgroup"]
    y_pos = np.arange(len(demo_df))
    h = 0.28
    axes[0].barh(y_pos - h, demo_df["recall_tpr"], height=h, color=COLOR_STAY, label="Recall (TPR)")
    axes[0].barh(y_pos, demo_df["precision"], height=h, color=COLOR_ACCENT, label="Precision")
    axes[0].barh(y_pos + h, demo_df["fpr"], height=h, color=COLOR_CHURN, label="False Positive Rate")
    axes[0].set_yticks(y_pos)
    axes[0].set_yticklabels(demo_df["label"], fontsize=9.5)
    axes[0].set_xlim(0, 1.05)
    axes[0].set_title(f"Demographic Parity Check (t={opt_thresh:.2f})", fontweight="bold", pad=28)
    axes[0].set_xlabel("Rate")
    axes[0].legend(fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3, frameon=True)

    cont_df = fairness_df[fairness_df["group"] == "Contract"].copy()
    y_pos2 = np.arange(len(cont_df))
    axes[1].barh(y_pos2 - 0.18, cont_df["actual_churn_rate"], height=0.32, color=COLOR_CHURN, label="Actual Churn Rate")
    axes[1].barh(y_pos2 + 0.18, cont_df["predicted_positive_rate"], height=0.32, color=COLOR_STAY, label="Flagged Rate (Pred=1)")
    axes[1].set_yticks(y_pos2)
    axes[1].set_yticklabels(cont_df["subgroup"], fontsize=10)
    axes[1].set_xlim(0, 1.0)
    axes[1].set_title(f"Contract Segment Alert Volume (t={opt_thresh:.2f})", fontweight="bold", pad=28)
    axes[1].set_xlabel("Proportion of Customers")
    axes[1].legend(fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=True)
    fig.suptitle("Subgroup Performance & Fairness Audit (Held-Out Test Set)", fontsize=13, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(FIGURES_DIR / "eval_06_fairness_audit.png")
    plt.close(fig)


def run_training() -> dict[str, Any]:
    """Run complete end-to-end training, tuning, evaluation, and artifact export."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    if not CLEAN_DATA_PATH.exists():
        df, _ = run_data_prep()
    else:
        df = pd.read_csv(CLEAN_DATA_PATH)

    X = df.drop(columns=[ID_COL, TARGET_COL])
    y = (df[TARGET_COL] == "Yes").astype(int).values

    # Stratified split to preserve ~26.5% churn rate in both train and test
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    print(f"Train shape: {X_train.shape} (churn rate: {y_train.mean():.4f})")
    print(f"Test shape:  {X_test.shape} (churn rate: {y_test.mean():.4f})")

    # 1. Feature Engineering Ablation Check
    ablation = run_ablation_check(X_train, y_train, cv)
    print(f"Ablation check (LR): {ablation}")

    # 2. Define candidate model suites & hyperparameter grids (tuned ONLY on train)
    model_specs = [
        {
            "name": "Logistic Regression",
            "estimator": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
            "param_grid": {"model__C": [0.05, 0.2, 0.5, 1.0, 3.0]},
            "scale_numeric": True,
        },
        {
            "name": "Logistic Regression (Balanced)",
            "estimator": LogisticRegression(
                max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
            ),
            "param_grid": {"model__C": [0.05, 0.2, 0.5, 1.0, 3.0]},
            "scale_numeric": True,
        },
        {
            "name": "Decision Tree",
            "estimator": DecisionTreeClassifier(random_state=RANDOM_STATE),
            "param_grid": {
                "model__max_depth": [4, 5, 6, 8],
                "model__min_samples_leaf": [15, 25, 40],
                "model__class_weight": [None, "balanced"],
            },
            "scale_numeric": False,
        },
        {
            "name": "Random Forest",
            "estimator": RandomForestClassifier(
                n_estimators=200, random_state=RANDOM_STATE, n_jobs=1
            ),
            "param_grid": {
                "model__max_depth": [6, 8, 12],
                "model__min_samples_leaf": [5, 15],
                "model__class_weight": [None, "balanced_subsample"],
            },
            "scale_numeric": False,
        },
        {
            "name": "Gradient Boosting",
            "estimator": GradientBoostingClassifier(random_state=RANDOM_STATE),
            "param_grid": {
                "model__n_estimators": [100, 180],
                "model__learning_rate": [0.03, 0.06],
                "model__max_depth": [2, 3],
                "model__subsample": [0.85],
            },
            "scale_numeric": False,
        },
        {
            "name": "HistGradientBoosting",
            "estimator": HistGradientBoostingClassifier(random_state=RANDOM_STATE),
            "param_grid": {
                "model__learning_rate": [0.03, 0.05],
                "model__max_iter": [120, 200],
                "model__max_depth": [3, 4],
                "model__l2_regularization": [1.0, 5.0],
            },
            "scale_numeric": False,
        },
    ]

    fitted_models: dict[str, Pipeline] = {}
    comparison_rows: list[dict[str, Any]] = []
    scoring = {
        "roc_auc": "roc_auc",
        "pr_auc": "average_precision",
        "f1": "f1",
        "recall": "recall",
        "precision": "precision",
    }

    for spec in model_specs:
        name = spec["name"]
        print(f"Tuning & evaluating: {name} ...")
        pipe = _make_pipeline(
            spec["estimator"],
            use_engineered=True,
            scale_numeric=spec["scale_numeric"],
        )
        grid = GridSearchCV(
            pipe,
            param_grid=spec["param_grid"],
            scoring="roc_auc",
            cv=cv,
            n_jobs=1,
            refit=True,
        )
        grid.fit(X_train, y_train)
        best_est: Pipeline = grid.best_estimator_
        fitted_models[name] = best_est

        cv_res = cross_validate(
            best_est, X_train, y_train, cv=cv, scoring=scoring, n_jobs=1
        )
        train_proba = best_est.predict_proba(X_train)[:, 1]
        test_proba = best_est.predict_proba(X_test)[:, 1]

        train_metrics = _compute_metrics(y_train, train_proba, threshold=0.5)
        test_metrics = _compute_metrics(y_test, test_proba, threshold=0.5)

        row = {
            "model_name": name,
            "best_params": json.dumps(grid.best_params_),
            "cv_roc_auc_mean": round(float(cv_res["test_roc_auc"].mean()), 4),
            "cv_roc_auc_std": round(float(cv_res["test_roc_auc"].std()), 4),
            "cv_pr_auc_mean": round(float(cv_res["test_pr_auc"].mean()), 4),
            "cv_f1_mean": round(float(cv_res["test_f1"].mean()), 4),
            "cv_recall_mean": round(float(cv_res["test_recall"].mean()), 4),
            "cv_precision_mean": round(float(cv_res["test_precision"].mean()), 4),
            "train_roc_auc": train_metrics["roc_auc"],
            "train_f1": train_metrics["f1"],
            "test_accuracy": test_metrics["accuracy"],
            "test_precision": test_metrics["precision"],
            "test_recall": test_metrics["recall"],
            "test_f1": test_metrics["f1"],
            "test_roc_auc": test_metrics["roc_auc"],
            "test_pr_auc": test_metrics["pr_auc"],
            "test_brier": test_metrics["brier_score"],
            "train_test_auc_gap": round(
                train_metrics["roc_auc"] - test_metrics["roc_auc"], 4
            ),
            "test_tn": test_metrics["tn"],
            "test_fp": test_metrics["fp"],
            "test_fn": test_metrics["fn"],
            "test_tp": test_metrics["tp"],
        }
        comparison_rows.append(row)

    comparison_df = pd.DataFrame(comparison_rows).sort_values(
        by=["cv_roc_auc_mean", "cv_pr_auc_mean"], ascending=False
    ).reset_index(drop=True)
    comparison_df.to_csv(MODEL_COMPARISON_PATH, index=False)

    # Select final model based on CV ROC-AUC (ties broken by PR-AUC & lower Brier)
    # Also note interpretability & generalization gap
    best_row = comparison_df.iloc[0]
    best_name = str(best_row["model_name"])
    best_pipe = fitted_models[best_name]
    print(f"\n>>> Selected Final Model (by CV ROC-AUC): {best_name}")
    print(
        f"    CV ROC-AUC={best_row['cv_roc_auc_mean']:.4f} ± {best_row['cv_roc_auc_std']:.4f} | "
        f"Test ROC-AUC={best_row['test_roc_auc']:.4f} | Test PR-AUC={best_row['test_pr_auc']:.4f} | "
        f"Test Brier={best_row['test_brier']:.4f} | Gap={best_row['train_test_auc_gap']:.4f}"
    )

    # 3. Leakage-free Threshold Selection via CV Out-of-Fold Probabilities
    oof_proba = cross_val_predict(
        best_pipe, X_train, y_train, cv=cv, method="predict_proba", n_jobs=1
    )[:, 1]
    threshold_info = _find_optimal_thresholds(y_train, oof_proba)
    opt_thresh = threshold_info["best_cost_threshold"]
    f1_thresh = threshold_info["best_f1_threshold"]

    # Evaluate final model on strictly held-out test set at 3 thresholds
    best_test_proba = best_pipe.predict_proba(X_test)[:, 1]
    test_default = _compute_metrics(y_test, best_test_proba, 0.50)
    test_f1_opt = _compute_metrics(y_test, best_test_proba, f1_thresh)
    test_cost_opt = _compute_metrics(y_test, best_test_proba, opt_thresh)

    # Classification report text
    report_lines = [
        f"Final Model: {best_name}",
        f"Best Params: {best_row['best_params']}",
        "",
        "=== Held-Out Test Set @ Default Threshold (0.50) ===",
        classification_report(
            y_test,
            (best_test_proba >= 0.50).astype(int),
            target_names=["Retained (0)", "Churned (1)"],
            digits=4,
        ),
        f"=== Held-Out Test Set @ Business Cost-Optimal Threshold ({opt_thresh:.2f}) ===",
        f"(Assumes FN=${DEFAULT_COST_FN:.0f}, FP=${DEFAULT_COST_FP:.0f}; chosen strictly on Train CV OOF)",
        classification_report(
            y_test,
            (best_test_proba >= opt_thresh).astype(int),
            target_names=["Retained (0)", "Churned (1)"],
            digits=4,
        ),
    ]
    CLASSIFICATION_REPORT_PATH.write_text("\n".join(report_lines), encoding="utf-8")

    # 4. Global Interpretability: Permutation Importance on Held-Out Test Set
    perm = permutation_importance(
        best_pipe,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=15,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    perm_imp_df = pd.DataFrame(
        {
            "feature": list(X_test.columns),
            "importance_mean": np.round(perm.importances_mean, 5),
            "importance_std": np.round(perm.importances_std, 5),
        }
    ).sort_values("importance_mean", ascending=False).reset_index(drop=True)
    perm_imp_df.to_csv(FEATURE_IMPORTANCE_PATH, index=False)

    # If Logistic Regression is selected, also save odds ratios; otherwise also
    # inspect the best Logistic Regression coefficients for complementary insight
    coef_df = _extract_model_coefficients(best_pipe)
    if coef_df is not None:
        coef_df.to_csv(ARTIFACTS_DIR / "logistic_coefficients.csv", index=False)
    lr_ref = fitted_models.get("Logistic Regression")
    if lr_ref is not None:
        lr_coef_df = _extract_model_coefficients(lr_ref)
        if lr_coef_df is not None:
            lr_coef_df.to_csv(ARTIFACTS_DIR / "reference_lr_coefficients.csv", index=False)

    # 5. Fairness / Subgroup Slice Audit on Test Set
    fairness_df = _fairness_slice_audit(X_test, y_test, best_test_proba, opt_thresh)
    fairness_df.to_csv(FAIRNESS_AUDIT_PATH, index=False)

    # 6. Save model & metadata (including baseline medians/modes for local explanations)
    baseline_profile = {}
    for col in X_train.columns:
        if pd.api.types.is_numeric_dtype(X_train[col]):
            baseline_profile[col] = float(X_train[col].median())
        else:
            baseline_profile[col] = str(X_train[col].mode().iloc[0])

    # Numeric bounds from train set for validation hints
    numeric_ranges = {
        col: {
            "min": round(float(X_train[col].min()), 2),
            "max": round(float(X_train[col].max()), 2),
            "median": round(float(X_train[col].median()), 2),
        }
        for col in ["tenure", "MonthlyCharges", "TotalCharges"]
    }

    joblib.dump(best_pipe, MODEL_PATH)

    metadata = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "cv_folds": CV_FOLDS,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_churn_rate": round(float(y_train.mean()), 4),
        "test_churn_rate": round(float(y_test.mean()), 4),
        "input_features": list(X_train.columns),
        "numeric_ranges": numeric_ranges,
        "baseline_profile": baseline_profile,
        "selected_model_name": best_name,
        "selected_model_params": json.loads(best_row["best_params"]),
        "is_linear_model": bool(coef_df is not None),
        "feature_engineering_ablation": ablation,
        "thresholds": {
            "default": 0.50,
            "best_f1_cv": f1_thresh,
            "best_cost_cv": opt_thresh,
            "cost_assumption": threshold_info["cost_assumption"],
        },
        "test_metrics_default_050": test_default,
        "test_metrics_best_f1": test_f1_opt,
        "test_metrics_best_cost": test_cost_opt,
        "cv_summary_selected": {
            "roc_auc_mean": float(best_row["cv_roc_auc_mean"]),
            "roc_auc_std": float(best_row["cv_roc_auc_std"]),
            "pr_auc_mean": float(best_row["cv_pr_auc_mean"]),
            "f1_mean": float(best_row["cv_f1_mean"]),
        },
        "top_10_permutation_features": perm_imp_df.head(10).to_dict(orient="records"),
    }
    with METADATA_PATH.open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    # 7. Generate all evaluation plots
    _generate_evaluation_figures(
        comparison_df=comparison_df,
        fitted_models=fitted_models,
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        best_name=best_name,
        threshold_info=threshold_info,
        perm_imp_df=perm_imp_df,
        coef_df=coef_df,
        fairness_df=fairness_df,
        cv=cv,
    )

    print("\n--- Model Comparison Summary ---")
    print(
        comparison_df[
            [
                "model_name",
                "cv_roc_auc_mean",
                "test_roc_auc",
                "test_pr_auc",
                "test_f1",
                "test_recall",
                "test_precision",
                "test_brier",
                "train_test_auc_gap",
            ]
        ].to_string(index=False)
    )
    print(f"\nSaved best model to: {MODEL_PATH}")
    print(f"Saved metadata to:   {METADATA_PATH}")
    return metadata


if __name__ == "__main__":
    run_training()
