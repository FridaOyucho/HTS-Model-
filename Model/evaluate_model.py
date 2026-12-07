"""HTS XGBoost model development module.
Split from xgboostmodel_functions.py without changing the core modelling logic.
"""
import os
import time
from itertools import product
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import sparse as scipy_sparse
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score, classification_report, confusion_matrix, precision_recall_curve, precision_score, recall_score, roc_curve)
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from statsmodels.stats.proportion import proportion_confint
from xgboost import XGBClassifier

def predict_at_threshold(y_prob, threshold):
    """
    Convert predicted probabilities into binary predictions
    using a specified classification threshold.
    """
    y_prob = np.asarray(y_prob)

    y_pred = (y_prob >= threshold).astype(int)

    return y_pred

TARGET_COL = "FinalTestResult"
SENSITIVITY_TARGETS = (0.90, 0.95)
TARGETS_PCT = {90: 0.90, 95: 0.95}
MIN_POSITIVES = 50
RANDOM_STATE = 2231
MODEL_DIR = "/content" if os.path.isdir("/content") else "."
HYPERPARAMETER_GRID = {"max_depth": [5], "learning_rate": [0.05], "scale_pos_weight": [1], "subsample": [0.8]}


def report_test_performance(y_test_enc, y_prob, threshold, label):
    """Print a classification report at the given threshold and return predictions."""
    y_pred = predict_at_threshold(y_prob, threshold)
    print(f"TEST PERFORMANCE - {label} TARGET")
    print(classification_report(y_test_enc, y_pred, digits=4))
    return y_pred

def test_positivity_and_yield(y_test_enc, y_prob, thresholds):
    """Positivity rate, plus sensitivity / precision / share of population tested per threshold."""
    positivity_rate = y_test_enc.mean()
    print(f"Test positivity rate: {positivity_rate:.4%}")

    for target, threshold in thresholds:
        y_pred = predict_at_threshold(y_prob, threshold)
        tn, fp, fn, tp = confusion_matrix(y_test_enc, y_pred).ravel()
        print(f"\nTarget sensitivity: {target:.0%}")
        print(f"Threshold: {threshold:.6f}")
        print(f"Actual test sensitivity: {tp / (tp + fn):.2%}")
        print(f"Precision: {tp / (tp + fp):.2%}")
        print(f"Population Tested: {(tp + fp) / len(y_test_enc):.2%}")
    return positivity_rate

def plot_pr_curve(y_test_enc, y_prob, threshold_90, threshold_95):
    """Precision-recall curve with the 90% and 95% operating points marked."""
    precision_test, recall_test, _ = precision_recall_curve(y_test_enc, y_prob)
    ap_test = average_precision_score(y_test_enc, y_prob)
    prevalence = np.mean(y_test_enc)

    y_pred_90 = predict_at_threshold(y_prob, threshold_90)
    y_pred_95 = predict_at_threshold(y_prob, threshold_95)
    recall_90 = recall_score(y_test_enc, y_pred_90)
    precision_90 = precision_score(y_test_enc, y_pred_90)
    recall_95 = recall_score(y_test_enc, y_pred_95)
    precision_95 = precision_score(y_test_enc, y_pred_95)

    plt.figure(figsize=(9, 7))
    plt.plot(recall_test, precision_test, linewidth=2,
             label=f"Test PR Curve (AP = {ap_test:.3f})")
    plt.axhline(y=prevalence, color="gray", linestyle="--", linewidth=1.5,
                label=f"Test positivity rate = {prevalence:.2%}")
    plt.scatter(recall_90, precision_90, color="red", s=120, zorder=5,
                label=f"90% target: Recall={recall_90:.2%}, Precision={precision_90:.2%}")
    plt.scatter(recall_95, precision_95, color="green", s=120, zorder=5,
                label=f"95% target: Recall={recall_95:.2%}, Precision={precision_95:.2%}")
    plt.axvline(recall_90, color="red", linestyle=":", alpha=0.6)
    plt.axvline(recall_95, color="green", linestyle=":", alpha=0.6)
    plt.xlabel("Recall (Sensitivity)")
    plt.ylabel("Precision")
    plt.title("Precision-Recall Curve with 90% and 95% Sensitivity Operating Points")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.show()
    return y_pred_90, y_pred_95

def plot_confusion_matrix(y_true, y_pred, title, cmap="Blues"):
    """Confusion matrix plot; returns the matrix."""
    cm = confusion_matrix(y_true, y_pred)
    ConfusionMatrixDisplay(
        confusion_matrix=cm, display_labels=["Negative", "Positive"]
    ).plot(cmap=cmap, values_format=",d", colorbar=False)
    plt.title(title)
    plt.tight_layout()
    plt.show()
    return cm

def build_scored_frame(df, y_enc, model, X_enc):
    """Copy of `df` with `actual` (0/1) and `score` (predicted probability) columns."""
    scored = df.copy()
    scored["actual"] = np.asarray(y_enc)
    scored["score"] = model.predict_proba(X_enc)[:, 1]
    return scored

def check_scored_frame(scored, X_enc, y_enc):
    """Sanity checks that rows line up with the encoded matrices."""
    print("rows:", len(scored))
    print("X_enc rows:", X_enc.shape[0])
    print("y_enc rows:", len(y_enc))
    print("Positives (y):", np.asarray(y_enc).sum())
    print("Positives (frame):", scored["actual"].sum())
    print(scored[["County", "actual", "score"]].head())

def summarize_group(g, col, alpha=0.05):
    """Sensitivity (with Wilson CI), precision and share tested for one group."""
    tn, fp, fn, tp = confusion_matrix(g["actual"], g[col], labels=[0, 1]).ravel()
    pos = tp + fn
    if pos > 0:
        lo, hi = proportion_confint(tp, pos, alpha=alpha, method="wilson")
        sens = tp / pos * 100
    else:
        lo = hi = sens = np.nan
    return pd.Series({
        "N": len(g),
        "Positives": pos,
        "Sensitivity_%": sens,
        "Sens_CI_Lower_%": lo * 100,
        "Sens_CI_Upper_%": hi * 100,
        "Precision_%": tp / (tp + fp) * 100 if (tp + fp) else np.nan,
        "Share_Tested_%": (tp + fp) / len(g) * 100,
    })

def evaluate_county_performance(test_data, thr_table, global_thr, targets=TARGETS_PCT):
    """
    Apply the county / global thresholds in `thr_table` to `test_data`.
    Returns (test_data_with_predictions, perf) where perf[90] and perf[95] are county tables.
    """
    test_data = test_data.copy()
    thr_map = thr_table.set_index("County")
    perf = {}

    for t, target in targets.items():
        test_data[f"thr_{t}"] = (
            test_data["County"].map(thr_map[f"Threshold_{t}"]).fillna(global_thr[t])
        )
        test_data[f"pred_{t}"] = (test_data["score"] >= test_data[f"thr_{t}"]).astype(int)

        p = pd.DataFrame({
            county: summarize_group(g, f"pred_{t}")
            for county, g in test_data.groupby("County")
        }).T
        p.index.name = "County"
        p["Threshold_Source"] = thr_map["Threshold_Source"]
        p["CI_Includes_Target"] = (
            (p["Sens_CI_Lower_%"] <= target * 100) & (p["Sens_CI_Upper_%"] >= target * 100)
        )
        p["Lower_Bound_Meets_Target"] = p["Sens_CI_Lower_%"] >= target * 100
        perf[t] = p.round(2)

    return test_data, perf

def plot_county_ci(perf, test_data, targets=TARGETS_PCT,
                   save_path="county_sensitivity_CI_bands.png"):
    """Side-by-side sensitivity-by-county plots with 95% CI bands."""
    order = perf[95].sort_values("Sensitivity_%").index
    colors = {"County-specific": "#1f77b4", "Global (grouped)": "#ff7f0e"}

    fig, axes = plt.subplots(1, 2, figsize=(15, 11), sharey=True)
    for ax, (t, target) in zip(axes, targets.items()):
        d = perf[t].loc[order]
        y = np.arange(len(d))
        c = d["Threshold_Source"].map(colors)
        overall = summarize_group(test_data, f"pred_{t}")

        ax.axvspan(overall["Sens_CI_Lower_%"], overall["Sens_CI_Upper_%"],
                   color="grey", alpha=0.15, zorder=0)
        ax.axvline(overall["Sensitivity_%"], color="grey", lw=1, zorder=1)
        ax.barh(y, d["Sens_CI_Upper_%"] - d["Sens_CI_Lower_%"],
                left=d["Sens_CI_Lower_%"], height=0.6, color=c, alpha=0.35, zorder=2)
        ax.scatter(d["Sensitivity_%"], y, color=c, s=25, zorder=3)
        ax.axvline(target * 100, color="red", ls="--", lw=1.5, zorder=4)
        ax.set_yticks(y)
        ax.set_yticklabels(d.index, fontsize=8)
        ax.set_xlabel("Sensitivity (%) with 95% CI")
        ax.set_title(f"{t}% sensitivity target")
        ax.grid(axis="x", alpha=0.3)
        ax.set_xlim(max(0, d["Sens_CI_Lower_%"].min() - 2), 100.5)

    fig.legend(handles=[
        Patch(facecolor=colors["County-specific"], alpha=0.5, label="County-specific threshold (CI band)"),
        Patch(facecolor=colors["Global (grouped)"], alpha=0.5, label="Global threshold (CI band)"),
        Patch(facecolor="grey", alpha=0.25, label="Overall 95% CI"),
        Line2D([0], [0], color="red", ls="--", label="Target"),
    ], loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Sensitivity by county with 95% CI bands (test set)", fontsize=14)
    plt.tight_layout(rect=[0, 0.04, 1, 0.97])
    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show()
    return fig
