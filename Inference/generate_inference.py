"""Transform prepared HTS data and generate probabilities and recommendations."""
import numpy as np
import pandas as pd


def transform_features(features, encoder):
    transformed = encoder.transform(features)
    expected = getattr(encoder, "n_features_in_", len(features.columns))
    if len(features.columns) != expected:
        raise ValueError(f"Encoder expected {expected} raw features; received {len(features.columns)}.")
    return transformed


def resolve_threshold(metadata, threshold_name=None, threshold=None):
    if threshold is not None:
        value = float(threshold)
    else:
        thresholds = metadata.get("thresholds", {})
        if threshold_name not in thresholds:
            raise KeyError(f"Threshold {threshold_name!r} is unavailable. Options: {list(thresholds)}")
        value = float(thresholds[threshold_name])
    if not 0 <= value <= 1:
        raise ValueError("The probability threshold must be between 0 and 1.")
    return value


def generate_predictions(model, encoded_features, threshold):
    probabilities = np.asarray(model.predict_proba(encoded_features))[:, 1]
    selected = (probabilities >= threshold).astype("int8")
    return probabilities, selected


def build_inference_output(original_data, probabilities, selected, threshold,
                           model_version, id_columns=("SiteCode", "PatientPk")):
    ids = [c for c in id_columns if c in original_data.columns]
    output = original_data[ids].copy()
    output["HTSProbability"] = probabilities
    output["SelectedForHTS"] = selected
    output["OperatingThreshold"] = float(threshold)
    output["ModelVersion"] = str(model_version)
    output["ScoredAtUTC"] = pd.Timestamp.now(tz="UTC")
    return output
