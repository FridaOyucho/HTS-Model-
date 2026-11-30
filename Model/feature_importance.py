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


def summarize_feature_importance(encoder, model, exclude=("County",)):
    """Importance (%) per encoded feature and rolled up to the base variable."""
    importance_df = pd.DataFrame({
        "feature": encoder.get_feature_names_out(),
        "importance": model.feature_importances_,
    })
    importance_df["importance_pct"] = (
        importance_df["importance"] / importance_df["importance"].sum() * 100
    )
    importance_df["base_feature"] = (
        importance_df["feature"]
        .str.replace(r"^(categorical__|remainder__)", "", regex=True)
        .str.split("_")
        .str[0]
    )
    feature_summary = (
        importance_df.groupby("base_feature")["importance_pct"]
        .sum()
        .sort_values(ascending=False)
        .reset_index()
    )
    feature_summary = feature_summary[~feature_summary["base_feature"].isin(exclude)]
    return importance_df, feature_summary
