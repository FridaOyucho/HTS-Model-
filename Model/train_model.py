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


def train_xgboost_grid(X_train_enc, y_train_enc, X_val_enc, y_val_enc,
                       grid=HYPERPARAMETER_GRID,
                       results_csv="xgb_hyperparameter_results.csv"):
    """
    Train one model per hyperparameter combination, keep the best by validation AUPRC.
    Returns (best_model, last_model, best_params, best_score, results_df).
    """
    configurations = list(product(
        grid["max_depth"], grid["learning_rate"],
        grid["scale_pos_weight"], grid["subsample"],
    ))
    total_runs = len(configurations)

    results, best_model, best_params = [], None, None
    best_score, last_model = float("-inf"), None
    search_start = time.perf_counter()

    for run_number, (max_depth, learning_rate, spw, subsample) in enumerate(configurations, start=1):
        print(
            f"Starting {run_number}/{total_runs} ({run_number / total_runs:.1%}): "
            f"depth={max_depth}, lr={learning_rate}, spw={spw}, subsample={subsample}",
            flush=True,
        )
        model = XGBClassifier(
            n_estimators=1000,
            max_depth=max_depth,
            learning_rate=learning_rate,
            scale_pos_weight=spw,
            subsample=subsample,
            random_state=RANDOM_STATE,
            eval_metric="aucpr",
            early_stopping_rounds=50,
            n_jobs=-1,
        )
        model.fit(X_train_enc, y_train_enc,
                  eval_set=[(X_val_enc, y_val_enc)], verbose=False)

        score = model.best_score
        params = {"max_depth": max_depth, "learning_rate": learning_rate,
                  "scale_pos_weight": spw, "subsample": subsample}
        results.append({**params, "validation_aucpr": score,
                        "best_iteration": model.best_iteration})
        last_model = model

        if score > best_score:
            best_score, best_model, best_params = score, model, params

        elapsed = time.perf_counter() - search_start
        eta = (elapsed / run_number) * (total_runs - run_number)
        print(f"Completed {run_number}/{total_runs}; AUPRC={score:.5f}; "
              f"elapsed={elapsed / 60:.1f} min; ETA={eta / 60:.1f} min", flush=True)

    results_df = (
        pd.DataFrame(results)
        .sort_values("validation_aucpr", ascending=False)
        .reset_index(drop=True)
    )
    results_df.to_csv(results_csv, index=False)

    print(f"Completed {len(results)} of {total_runs} configurations")
    print("Best parameters:", best_params)
    print("Best validation AUPRC:", best_score)
    print("Best iteration:", best_model.best_iteration)
    return best_model, last_model, best_params, best_score, results_df
