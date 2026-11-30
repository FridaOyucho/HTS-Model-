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


def get_categorical_columns(X):
    """Names of non-numeric (categorical / text) columns."""
    return [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]

def build_encoder(X_train):
    """Create the one-hot ColumnTransformer for the categorical columns."""
    categorical_cols = get_categorical_columns(X_train)
    return ColumnTransformer(
        transformers=[
            ("categorical",
             OneHotEncoder(handle_unknown="ignore", dtype=np.float32),
             categorical_cols)
        ],
        remainder="passthrough",
        sparse_threshold=1.0,
    )

def encode_features(X_train, X_val, X_test):
    """Fit encoder on train, transform all splits into CSR sparse matrices."""
    encoder = build_encoder(X_train)
    X_train_enc = scipy_sparse.csr_matrix(encoder.fit_transform(X_train))
    X_val_enc = scipy_sparse.csr_matrix(encoder.transform(X_val))
    X_test_enc = scipy_sparse.csr_matrix(encoder.transform(X_test))
    feature_names = encoder.get_feature_names_out()

    print("Same features in train & val:", X_train_enc.shape[1] == X_val_enc.shape[1])
    print("Same features in train & test:", X_train_enc.shape[1] == X_test_enc.shape[1])
    return encoder, X_train_enc, X_val_enc, X_test_enc, feature_names

def preview_encoded(X_enc, feature_names, n_rows=5, n_cols=10):
    """Small dense preview of the sparse matrix."""
    return pd.DataFrame(
        X_enc[:n_rows, :n_cols].toarray(), columns=feature_names[:n_cols]
    )

def describe_sparse_matrix(X_enc):
    """Print shape, dtype, non-zero count and density; return density."""
    print("shape:", X_enc.shape)
    print("dtype:", X_enc.dtype)
    print("stored nonzeros:", X_enc.nnz)
    density = X_enc.nnz / (X_enc.shape[0] * X_enc.shape[1])
    print(f"Sparse matrix density: {density:.6f}")
    return density

def encode_target(y_train, y_val, y_test):
    """Label-encode the target using the training-set mapping."""
    print(y_train.value_counts())
    label_encoder = LabelEncoder()
    y_train_enc = label_encoder.fit_transform(y_train)
    y_val_enc = label_encoder.transform(y_val)
    y_test_enc = label_encoder.transform(y_test)
    return label_encoder, y_train_enc, y_val_enc, y_test_enc

def compute_scale_pos_weight(y_train_enc):
    """negatives / positives – useful because HIV positivity is imbalanced."""
    neg = (y_train_enc == 0).sum()
    pos = (y_train_enc == 1).sum()
    value = neg / pos
    print(value)
    return value
