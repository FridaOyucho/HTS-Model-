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


def download_file(path):
    """Trigger a browser download in Colab; otherwise just report the path."""
    try:
        from google.colab import files
        files.download(path)
    except ImportError:
        print(f"Not running in Colab – file saved at: {path}")

def save_models(models, directory=MODEL_DIR, download=True):
    """Save {filename: model} with joblib and optionally download them."""
    paths = []
    for filename, model in models.items():
        path = os.path.join(directory, filename)
        joblib.dump(model, path)
        paths.append(path)
        if download:
            download_file(path)
    return paths

def load_models(xgb_path, best_path):
    """Load previously saved models."""
    xgb_model = joblib.load(xgb_path)
    best_model = joblib.load(best_path)
    print(type(xgb_model))
    print(type(best_model))
    return xgb_model, best_model
