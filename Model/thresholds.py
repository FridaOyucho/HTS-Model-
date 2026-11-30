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

TARGET_COL = "FinalTestResult"
SENSITIVITY_TARGETS = (0.90, 0.95)
TARGETS_PCT = {90: 0.90, 95: 0.95}
MIN_POSITIVES = 50
RANDOM_STATE = 2231
MODEL_DIR = "/content" if os.path.isdir("/content") else "."
HYPERPARAMETER_GRID = {"max_depth": [5], "learning_rate": [0.05], "scale_pos_weight": [1], "subsample": [0.8]}


def evaluate_default_threshold(model, X_enc, y_enc):
    """Precision and recall at the model's default 0.5 cut-off."""
    y_pred = model.predict(X_enc)
    precision = precision_score(y_enc, y_pred)
    recall = recall_score(y_enc, y_pred)
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    return precision, recall

def find_operating_points(y_true, y_prob, targets=SENSITIVITY_TARGETS):
    """Highest threshold that still reaches each target sensitivity (precision-recall curve)."""
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    points = {}
    for target in targets:
        # Exclude final recall value because thresholds is one element shorter
        valid = np.where(recall[:-1] >= target)[0]
        idx = valid[-1]
        points[target] = {
            "threshold": thresholds[idx],
            "recall": recall[idx],
            "precision": precision[idx],
        }
        print(f"\nTarget sensitivity: {target:.0%}")
        print(f"Validation sensitivity: {recall[idx]:.4f}")
        print(f"Validation precision: {precision[idx]:.4f}")
        print(f"Selected threshold: {thresholds[idx]:.6f}")
    return points

def freeze_thresholds(operating_points):
    """Pull out the 90% and 95% thresholds."""
    threshold_90 = operating_points[0.90]["threshold"]
    threshold_95 = operating_points[0.95]["threshold"]
    print("90% threshold:", threshold_90)
    print("95% threshold:", threshold_95)
    return threshold_90, threshold_95

def build_global_thresholds_df(operating_points):
    """Summary table of the global (validation-derived) thresholds."""
    rows = [
        {
            "Target_Sensitivity_%": int(round(target * 100)),
            "Threshold": p["threshold"],
            "Validation_Sensitivity_%": p["recall"] * 100,
            "Validation_Precision_%": p["precision"] * 100,
        }
        for target, p in operating_points.items()
    ]
    return pd.DataFrame(rows).round(6)

def predict_at_threshold(y_prob, threshold):
    """Binary predictions at a given probability threshold."""
    return (y_prob >= threshold).astype(int)

def get_threshold(y, score, target):
    """First ROC point reaching `target` sensitivity -> (threshold, sensitivity)."""
    fpr, tpr, thresholds = roc_curve(y, score, drop_intermediate=False)
    idx = np.where(tpr >= target)[0][0]
    return thresholds[idx], tpr[idx]

def thresholds_by_group(val_data, group_col):
    """Validation thresholds at 90% / 95% sensitivity for each level of `group_col`."""
    rows = []
    for level, g in val_data.groupby(group_col):
        if g["actual"].nunique() < 2:
            continue
        thr90, sens90 = get_threshold(g["actual"], g["score"], 0.90)
        thr95, sens95 = get_threshold(g["actual"], g["score"], 0.95)
        rows.append({
            group_col: level,
            "N": len(g),
            "Positive_Cases": int(g["actual"].sum()),
            "Threshold_90": thr90,
            "Validation_Sensitivity_90": sens90 * 100,
            "Threshold_95": thr95,
            "Validation_Sensitivity_95": sens95 * 100,
        })
    return pd.DataFrame(rows).round(6)

def county_thresholds_validation(val_data, global_threshold_90, global_threshold_95,
                                 min_positives=MIN_POSITIVES):
    """
    County thresholds from VALIDATION data.
    Counties with more than `min_positives` positives get their own threshold;
    the rest use the frozen global validation thresholds.
    """
    rows = []
    for county in sorted(val_data["County"].dropna().unique()):
        county_df = val_data[val_data["County"] == county]
        positives = int(county_df["actual"].sum())

        if county_df["actual"].nunique() < 2:
            continue

        if positives > min_positives:
            threshold90, sensitivity90 = get_threshold(county_df["actual"], county_df["score"], 0.90)
            threshold95, sensitivity95 = get_threshold(county_df["actual"], county_df["score"], 0.95)
            sensitivity90, sensitivity95 = sensitivity90 * 100, sensitivity95 * 100
            source = "County-specific"
        else:
            threshold90, threshold95 = global_threshold_90, global_threshold_95
            pred90 = (county_df["score"] >= threshold90).astype(int)
            pred95 = (county_df["score"] >= threshold95).astype(int)
            actual_pos = county_df["actual"] == 1
            sensitivity90 = pred90[actual_pos].sum() / positives * 100 if positives > 0 else np.nan
            sensitivity95 = pred95[actual_pos].sum() / positives * 100 if positives > 0 else np.nan
            source = "Global"

        rows.append({
            "County": county,
            "N": len(county_df),
            "Positive_Cases": positives,
            "Threshold_Source": source,
            "Threshold_90": threshold90,
            "Validation_Sensitivity_90": sensitivity90,
            "Threshold_95": threshold95,
            "Validation_Sensitivity_95": sensitivity95,
        })
    return pd.DataFrame(rows).sort_values("County").reset_index(drop=True).round(6)

def thr_for_sens(y, score, target):
    """Threshold giving at least `target` sensitivity."""
    return get_threshold(y, score, target)[0]

def build_county_threshold_table(data, targets=TARGETS_PCT, min_pos=MIN_POSITIVES):
    """
    Global thresholds + county thresholds computed from `data`
    (needs `actual`, `score`, `County` columns).
    Returns (threshold_table, global_thr).
    """
    global_thr = {t: thr_for_sens(data["actual"], data["score"], v) for t, v in targets.items()}

    rows = []
    for county, g in data.groupby("County"):
        pos = int(g["actual"].sum())
        eligible = pos > min_pos and g["actual"].nunique() == 2
        row = {
            "County": county,
            "Positives": pos,
            "Threshold_Source": "County-specific" if eligible else "Global (grouped)",
        }
        for t, v in targets.items():
            row[f"Threshold_{t}"] = (
                thr_for_sens(g["actual"], g["score"], v) if eligible else global_thr[t]
            )
        rows.append(row)

    thr_table = pd.DataFrame(rows).sort_values("County").reset_index(drop=True)
    return thr_table, global_thr
