"""
train_model.py  -  HTS XGBoost model
====================================
sparse_train / sparse_val / sparse_test (from data_prep.py)
    -> one-hot encoding fitted on TRAIN only
    -> XGBoost (hyper-parameter grid, early stopping on validation AUPRC)
    -> 90% and 95% sensitivity thresholds chosen on VALIDATION only
    -> evaluation on TEST using the frozen validation thresholds
       (global, by sex, by population type, by county)
    -> saved model, preprocessors, thresholds, plots and an Excel workbook
"""
import json
import time
from itertools import product
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # no display needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy import sparse as scipy_sparse
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (ConfusionMatrixDisplay, average_precision_score,
                             classification_report, confusion_matrix,
                             precision_recall_curve, precision_score, recall_score,
                             roc_curve)
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from xgboost import XGBClassifier

SEED = 2231
TARGET = "FinalTestResult"
TARGETS = (0.90, 0.95)
MIN_POSITIVES_FOR_COUNTY_THRESHOLD = 50

COLS_TO_DROP = ["EMR", "SDP", "PatientPk", "MFL_Code", "SiteCode", "Latitude", "Longitude",
                "Facility_Name", "SubCounty", "ClientTestedAs", "CoupleDiscordant",
                "VisitDate", "NumberOfPartners"]

# Hyper-parameter grid (one configuration = the settings used in the notebook)
PARAM_GRID = {
    "max_depth": [5],
    "learning_rate": [0.05],
    "scale_pos_weight": [1],
    "subsample": [0.8],
}


def _log(msg):
    print(f"[train_model] {msg}", flush=True)


# --------------------------------------------------------------------------- #
# 1. Load and encode
# --------------------------------------------------------------------------- #
def load_splits(processed_dir):
    splits = {}
    for name in ["train", "val", "test"]:
        df = pd.read_csv(Path(processed_dir) / f"sparse_{name}.csv", low_memory=False)
        splits[name] = df.drop(columns=COLS_TO_DROP, errors="ignore")
        _log(f"sparse_{name}: {splits[name].shape}")
    return splits


def encode(splits):
    X = {k: v.drop(columns=[TARGET]) for k, v in splits.items()}
    y = {k: v[TARGET] for k, v in splits.items()}

    # text columns -> one-hot (fitted on train only); numeric columns pass through
    categorical_cols = [c for c in X["train"].columns
                        if not pd.api.types.is_numeric_dtype(X["train"][c])]
    for k in X:
        X[k][categorical_cols] = X[k][categorical_cols].astype(object)

    encoder = ColumnTransformer(
        transformers=[("categorical",
                       OneHotEncoder(handle_unknown="ignore", dtype=np.float32),
                       categorical_cols)],
        remainder="passthrough", sparse_threshold=1.0)
    X_enc = {"train": scipy_sparse.csr_matrix(encoder.fit_transform(X["train"])),
             "val": scipy_sparse.csr_matrix(encoder.transform(X["val"])),
             "test": scipy_sparse.csr_matrix(encoder.transform(X["test"]))}
    assert X_enc["train"].shape[1] == X_enc["val"].shape[1] == X_enc["test"].shape[1]
    _log(f"Encoded feature matrix: {X_enc['train'].shape[1]} columns "
         f"({len(categorical_cols)} categorical inputs)")

    label_encoder = LabelEncoder()
    y_enc = {"train": label_encoder.fit_transform(y["train"]),
             "val": label_encoder.transform(y["val"]),
             "test": label_encoder.transform(y["test"])}
    _log(f"Classes: {list(label_encoder.classes_)}; "
         f"train positives: {y_enc['train'].sum():,} of {len(y_enc['train']):,}")
    return X, X_enc, y_enc, encoder, label_encoder


# --------------------------------------------------------------------------- #
# 2. Train
# --------------------------------------------------------------------------- #
def train(X_enc, y_enc):
    configs = list(product(*PARAM_GRID.values()))
    results, best_model, best_score, best_params = [], None, float("-inf"), None
    last_model = None
    t0 = time.perf_counter()

    for i, values in enumerate(configs, start=1):
        params = dict(zip(PARAM_GRID.keys(), values))
        _log(f"Run {i}/{len(configs)}: {params}")
        model = XGBClassifier(n_estimators=1000, random_state=SEED, eval_metric="aucpr",
                              early_stopping_rounds=50, n_jobs=-1, **params)
        model.fit(X_enc["train"], y_enc["train"],
                  eval_set=[(X_enc["val"], y_enc["val"])], verbose=False)
        score = model.best_score
        results.append({**params, "validation_aucpr": score,
                        "best_iteration": model.best_iteration})
        if score > best_score:
            best_model, best_score, best_params = model, score, params
        last_model = model
        elapsed = time.perf_counter() - t0
        _log(f"  AUPRC={score:.5f}  elapsed={elapsed / 60:.1f} min  "
             f"ETA={elapsed / i * (len(configs) - i) / 60:.1f} min")

    results_df = (pd.DataFrame(results).sort_values("validation_aucpr", ascending=False)
                  .reset_index(drop=True))
    _log(f"Best parameters: {best_params}  |  validation AUPRC: {best_score:.5f}")
    return best_model, last_model, results_df


# --------------------------------------------------------------------------- #
# 3. Thresholds (validation only)
# --------------------------------------------------------------------------- #
def global_thresholds(y_val, p_val):
    """Highest threshold on the validation PR curve that still reaches the sensitivity target."""
    precision, recall, thresholds = precision_recall_curve(y_val, p_val)
    points = {}
    for target in TARGETS:
        idx = np.where(recall[:-1] >= target)[0][-1]
        points[target] = {"threshold": float(thresholds[idx]),
                          "recall": float(recall[idx]),
                          "precision": float(precision[idx])}
        _log(f"Validation {target:.0%} target: threshold={thresholds[idx]:.6f} "
             f"sensitivity={recall[idx]:.4f} precision={precision[idx]:.4f}")
    return points


def roc_threshold(y, score, target):
    _, tpr, thr = roc_curve(y, score, drop_intermediate=False)
    idx = np.where(tpr >= target)[0][0]
    return float(thr[idx]), float(tpr[idx])


def group_thresholds(val_data, by):
    rows = []
    for key, g in val_data.groupby(by):
        if g["actual"].nunique() < 2:
            continue
        t90, s90 = roc_threshold(g["actual"], g["score"], 0.90)
        t95, s95 = roc_threshold(g["actual"], g["score"], 0.95)
        rows.append({by: key, "N": len(g), "Positive_Cases": int(g["actual"].sum()),
                     "Threshold_90": t90, "Validation_Sensitivity_90": s90 * 100,
                     "Threshold_95": t95, "Validation_Sensitivity_95": s95 * 100})
    return pd.DataFrame(rows)


def county_thresholds(val_data, glob):
    """County-specific threshold if the county has > 50 validation positives, otherwise global."""
    rows = []
    for county in sorted(val_data["County"].dropna().unique()):
        g = val_data[val_data["County"] == county]
        positives = int(g["actual"].sum())
        if g["actual"].nunique() < 2:
            continue
        if positives > MIN_POSITIVES_FOR_COUNTY_THRESHOLD:
            t90, s90 = roc_threshold(g["actual"], g["score"], 0.90)
            t95, s95 = roc_threshold(g["actual"], g["score"], 0.95)
            source = "County-specific"
        else:
            t90, t95 = glob[0.90]["threshold"], glob[0.95]["threshold"]
            pos = g["actual"] == 1
            s90 = (g["score"][pos] >= t90).mean()
            s95 = (g["score"][pos] >= t95).mean()
            source = "Global"
        rows.append({"County": county, "N": len(g), "Positive_Cases": positives,
                     "Threshold_Source": source, "Threshold_90": t90,
                     "Validation_Sensitivity_90": s90 * 100, "Threshold_95": t95,
                     "Validation_Sensitivity_95": s95 * 100})
    return pd.DataFrame(rows).sort_values("County").reset_index(drop=True)


# --------------------------------------------------------------------------- #
# 4. Test-set evaluation
# --------------------------------------------------------------------------- #
def wilson_ci(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    denom = 1 + z ** 2 / n
    centre = (p + z ** 2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / denom
    return centre - half, centre + half


def summarise(g, pred_col):
    tn, fp, fn, tp = confusion_matrix(g["actual"], g[pred_col], labels=[0, 1]).ravel()
    pos = tp + fn
    lo, hi = wilson_ci(tp, pos)
    return pd.Series({
        "N": len(g), "Positives": pos,
        "Sensitivity_%": tp / pos * 100 if pos else np.nan,
        "Sens_CI_Lower_%": lo * 100, "Sens_CI_Upper_%": hi * 100,
        "Precision_%": tp / (tp + fp) * 100 if (tp + fp) else np.nan,
        "Share_Tested_%": (tp + fp) / len(g) * 100})


def evaluate_global(y_test, p_test, glob, fig_dir):
    metrics, prevalence = {}, y_test.mean()
    preds = {t: (p_test >= glob[t]["threshold"]).astype(int) for t in TARGETS}
    report_lines = []
    for t in TARGETS:
        report_lines.append(f"TEST PERFORMANCE - {t:.0%} TARGET (validation threshold "
                            f"{glob[t]['threshold']:.6f})")
        report_lines.append(classification_report(y_test, preds[t], digits=4))
        tn, fp, fn, tp = confusion_matrix(y_test, preds[t]).ravel()
        metrics[f"{int(t * 100)}"] = {
            "threshold": glob[t]["threshold"], "test_sensitivity": tp / (tp + fn),
            "test_precision": tp / (tp + fp), "share_of_population_tested": (tp + fp) / len(y_test),
            "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}
    _log("Test positivity rate: {:.4%}".format(prevalence))
    for t in TARGETS:
        m = metrics[f"{int(t * 100)}"]
        _log(f"Test @ {t:.0%} target: sensitivity={m['test_sensitivity']:.2%} "
             f"precision={m['test_precision']:.2%} tested={m['share_of_population_tested']:.2%}")

    # Precision-recall curve with the two operating points
    precision, recall, _ = precision_recall_curve(y_test, p_test)
    ap = average_precision_score(y_test, p_test)
    plt.figure(figsize=(9, 7))
    plt.plot(recall, precision, linewidth=2, label=f"Test PR curve (AP = {ap:.3f})")
    plt.axhline(prevalence, color="gray", linestyle="--", label=f"Test positivity = {prevalence:.2%}")
    for t, colour in zip(TARGETS, ["red", "green"]):
        r, p = recall_score(y_test, preds[t]), precision_score(y_test, preds[t])
        plt.scatter(r, p, color=colour, s=120, zorder=5,
                    label=f"{t:.0%} target: recall={r:.2%}, precision={p:.2%}")
        plt.axvline(r, color=colour, linestyle=":", alpha=0.6)
    plt.xlabel("Recall (sensitivity)"); plt.ylabel("Precision")
    plt.title("Precision-recall curve with 90% and 95% sensitivity operating points")
    plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(fig_dir / "precision_recall_curve.png", dpi=200); plt.close()

    for t, cmap in zip(TARGETS, ["Blues", "Greens"]):
        ConfusionMatrixDisplay(confusion_matrix(y_test, preds[t]),
                               display_labels=["Negative", "Positive"]
                               ).plot(cmap=cmap, values_format=",d", colorbar=False)
        plt.title(f"Confusion matrix - {t:.0%} sensitivity target")
        plt.tight_layout()
        plt.savefig(fig_dir / f"confusion_matrix_{int(t * 100)}.png", dpi=200); plt.close()
    return metrics, "\n".join(report_lines)


def evaluate_by_county(test_data, county_thr, glob, fig_dir):
    thr_map = county_thr.set_index("County")
    perf = {}
    for t in TARGETS:
        col = f"Threshold_{int(t * 100)}"
        test_data[f"thr_{int(t * 100)}"] = (test_data["County"].map(thr_map[col])
                                            .fillna(glob[t]["threshold"]))
        test_data[f"pred_{int(t * 100)}"] = (test_data["score"] >= test_data[f"thr_{int(t * 100)}"]).astype(int)
        p = test_data.groupby("County").apply(lambda g: summarise(g, f"pred_{int(t * 100)}"))
        p["Threshold_Source"] = thr_map["Threshold_Source"].reindex(p.index).fillna("Global")
        p["CI_Includes_Target"] = (p["Sens_CI_Lower_%"] <= t * 100) & (p["Sens_CI_Upper_%"] >= t * 100)
        p["Lower_Bound_Meets_Target"] = p["Sens_CI_Lower_%"] >= t * 100
        perf[int(t * 100)] = p.round(2)

    order = perf[95].sort_values("Sensitivity_%").index
    colours = {"County-specific": "#1f77b4", "Global": "#ff7f0e"}
    fig, axes = plt.subplots(1, 2, figsize=(15, max(6, 0.28 * len(order) + 3)), sharey=True)
    for ax, t in zip(axes, TARGETS):
        d = perf[int(t * 100)].loc[order]
        y = np.arange(len(d))
        c = d["Threshold_Source"].map(colours)
        overall = summarise(test_data, f"pred_{int(t * 100)}")
        ax.axvspan(overall["Sens_CI_Lower_%"], overall["Sens_CI_Upper_%"], color="grey", alpha=0.15)
        ax.axvline(overall["Sensitivity_%"], color="grey", lw=1)
        ax.barh(y, d["Sens_CI_Upper_%"] - d["Sens_CI_Lower_%"], left=d["Sens_CI_Lower_%"],
                height=0.6, color=c, alpha=0.35)
        ax.scatter(d["Sensitivity_%"], y, color=c, s=25, zorder=3)
        ax.axvline(t * 100, color="red", ls="--", lw=1.5)
        ax.set_yticks(y); ax.set_yticklabels(d.index, fontsize=8)
        ax.set_xlabel("Sensitivity (%) with 95% CI"); ax.set_title(f"{int(t * 100)}% sensitivity target")
        ax.grid(axis="x", alpha=0.3)
        ax.set_xlim(max(0, d["Sens_CI_Lower_%"].min() - 2), 100.5)
    fig.legend(handles=[Patch(facecolor=colours["County-specific"], alpha=0.5, label="County-specific threshold"),
                        Patch(facecolor=colours["Global"], alpha=0.5, label="Global threshold"),
                        Patch(facecolor="grey", alpha=0.25, label="Overall 95% CI"),
                        Line2D([0], [0], color="red", ls="--", label="Target")],
               loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Sensitivity by county with 95% CI bands (test set, validation-derived thresholds)")
    plt.tight_layout(rect=[0, 0.04, 1, 0.97])
    plt.savefig(fig_dir / "county_sensitivity_CI_bands.png", dpi=200, bbox_inches="tight"); plt.close()
    return perf


def feature_importance(model, encoder):
    imp = pd.DataFrame({"feature": encoder.get_feature_names_out(),
                        "importance": model.feature_importances_})
    imp["importance_pct"] = imp["importance"] / imp["importance"].sum() * 100
    imp["base_feature"] = (imp["feature"].str.replace(r"^(categorical__|remainder__)", "", regex=True)
                           .str.split("_").str[0])
    summary = (imp.groupby("base_feature")["importance_pct"].sum()
               .sort_values(ascending=False).reset_index())
    return imp, summary[summary["base_feature"] != "County"]


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def run(processed_dir, models_dir, outputs_dir):
    t0 = time.perf_counter()
    models_dir, outputs_dir = Path(models_dir), Path(outputs_dir)
    fig_dir = outputs_dir / "figures"
    for d in (models_dir, outputs_dir, fig_dir):
        d.mkdir(parents=True, exist_ok=True)

    splits = load_splits(processed_dir)
    X, X_enc, y_enc, encoder, label_encoder = encode(splits)

    best_model, last_model, results_df = train(X_enc, y_enc)
    results_df.to_csv(outputs_dir / "xgb_hyperparameter_results.csv", index=False)

    # validation scores -> thresholds
    p_val = best_model.predict_proba(X_enc["val"])[:, 1]
    p_test = best_model.predict_proba(X_enc["test"])[:, 1]
    glob = global_thresholds(y_enc["val"], p_val)

    # test evaluation with frozen thresholds
    metrics, report_text = evaluate_global(y_enc["test"], p_test, glob, fig_dir)
    (outputs_dir / "test_classification_reports.txt").write_text(report_text)

    val_data = splits["val"].copy()
    val_data["actual"], val_data["score"] = y_enc["val"], p_val
    test_data = splits["test"].copy()
    test_data["actual"], test_data["score"] = y_enc["test"], p_test

    sex_thr = group_thresholds(val_data, "Sex")
    pop_thr = group_thresholds(val_data, "PopulationType")
    county_thr = county_thresholds(val_data, glob)
    county_perf = evaluate_by_county(test_data, county_thr, glob, fig_dir)
    imp, imp_summary = feature_importance(best_model, encoder)

    global_df = pd.DataFrame([{"Target_Sensitivity": f"{int(t * 100)}%", **glob[t]}
                              for t in TARGETS])
    global_df = global_df.rename(columns={"recall": "Validation_Sensitivity",
                                          "precision": "Validation_Precision",
                                          "threshold": "Threshold"})
    with pd.ExcelWriter(outputs_dir / "Final_Model_Thresholds_90_95.xlsx", engine="openpyxl") as w:
        global_df.to_excel(w, sheet_name="Global_Thresholds", index=False)
        sex_thr.round(6).to_excel(w, sheet_name="Sex_Thresholds", index=False)
        pop_thr.round(6).to_excel(w, sheet_name="PopulationType_Thresholds", index=False)
        county_thr.round(6).to_excel(w, sheet_name="County_Thresholds", index=False)
        county_perf[90].to_excel(w, sheet_name="County_Test_Perf_90")
        county_perf[95].to_excel(w, sheet_name="County_Test_Perf_95")
        imp_summary.to_excel(w, sheet_name="Feature_Importance", index=False)
        results_df.to_excel(w, sheet_name="Hyperparameters", index=False)

    # deployment artefacts
    joblib.dump(best_model, models_dir / "best_model.pkl")
    joblib.dump(last_model, models_dir / "xgb_model.pkl")
    joblib.dump(encoder, models_dir / "encoder.pkl")
    joblib.dump(label_encoder, models_dir / "label_encoder.pkl")
    thresholds = {
        "global": {f"{int(t * 100)}": glob[t]["threshold"] for t in TARGETS},
        "county": county_thr.set_index("County")[["Threshold_90", "Threshold_95", "Threshold_Source"]]
                  .to_dict(orient="index"),
        "sex": sex_thr.set_index("Sex")[["Threshold_90", "Threshold_95"]].to_dict(orient="index"),
        "population_type": pop_thr.set_index("PopulationType")[["Threshold_90", "Threshold_95"]]
                           .to_dict(orient="index")}
    (models_dir / "thresholds.json").write_text(json.dumps(thresholds, indent=2))
    (models_dir / "feature_columns.json").write_text(json.dumps(list(X["train"].columns), indent=2))
    (outputs_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2))
    _log(f"Done in {(time.perf_counter() - t0) / 60:.1f} min. "
         f"Models -> {models_dir} | Results -> {outputs_dir}")
    return metrics


if __name__ == "__main__":
    base = Path(__file__).resolve().parent
    run(base / "data" / "processed", base / "models", base / "outputs")
