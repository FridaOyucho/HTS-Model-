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

DATA_PATHS = {"sparse_train": "sparse_train (1).csv", "sparse_val": "sparse_val (1).csv", "sparse_test": "sparse_test (1).csv"}
COLS_TO_DROP = ["EMR", "SDP", "PatientPk", "MFL_Code", "SiteCode", "Latitude", "Longitude", "Facility_Name", "SubCounty", "ClientTestedAs", "CoupleDiscordant", "VisitDate", "NumberOfPartners"]


def load_datasets(paths):
    """Read each CSV in `paths` (name -> file path) into a dict of DataFrames."""
    datasets = {name: pd.read_csv(path) for name, path in paths.items()}
    print(datasets.keys())
    for name, df in datasets.items():
        print(name, df.shape)
    return datasets

def drop_columns(datasets, cols_to_drop):
    """Drop identifier / leakage columns from every dataset (missing columns are ignored)."""
    return {
        name: df.drop(columns=cols_to_drop, errors="ignore")
        for name, df in datasets.items()
    }

def report_dtypes(datasets):
    """Print a count of data types for each dataset."""
    for name, df in datasets.items():
        print(f"\n{name}")
        print(df.dtypes.value_counts())

def cast_string_columns_to_object(datasets):
    """Convert pandas string-typed columns to plain object dtype (in place)."""
    for df in datasets.values():
        str_cols = [
            c for c in df.columns
            if pd.api.types.is_string_dtype(df[c]) and df[c].dtype != object
        ]
        if str_cols:
            df[str_cols] = df[str_cols].astype(object)
    return datasets

def split_features_target(datasets, target_col=TARGET_COL):
    """Return X_train, y_train, X_val, y_val, X_test, y_test."""
    out = []
    for key in ("sparse_train", "sparse_val", "sparse_test"):
        df = datasets[key]
        out.extend([df.drop(columns=[target_col]), df[target_col]])
    return tuple(out)

def summarize_dtypes(X):
    """Table of variable names and data types, sorted by type."""
    return (
        pd.DataFrame({"Variable": X.columns, "Datatype": X.dtypes.astype(str)})
        .sort_values("Datatype")
    )

def print_unique_counts(X):
    """Print the number of unique values per column."""
    for col in X.columns:
        print(col, X[col].nunique())
