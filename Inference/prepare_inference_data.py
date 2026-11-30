"""Align new records with the feature schema learned during model development."""
import numpy as np
import pandas as pd
from .config import MODEL_DROP_COLUMNS


def drop_non_model_columns(data, drop_columns=MODEL_DROP_COLUMNS):
    return data.drop(columns=[c for c in drop_columns if c in data.columns], errors="ignore")


def cast_string_columns_to_object(data):
    result = data.copy()
    string_columns = result.select_dtypes(include=["string"]).columns
    result[string_columns] = result[string_columns].astype("object")
    return result


def align_raw_features(data, expected_columns, strict=False):
    """Add absent training features as NaN, discard unexpected features, preserve order."""
    expected_columns = list(expected_columns)
    missing = [c for c in expected_columns if c not in data.columns]
    unexpected = [c for c in data.columns if c not in expected_columns]
    if strict and missing:
        raise ValueError(f"Missing required raw features: {missing}")
    aligned = data.copy()
    for column in missing:
        aligned[column] = np.nan
    aligned = aligned.reindex(columns=expected_columns)
    return aligned, {"missing_features": missing, "unexpected_features": unexpected}


def prepare_model_features(data, expected_columns, strict=False):
    features = cast_string_columns_to_object(drop_non_model_columns(data))
    return align_raw_features(features, expected_columns, strict=strict)
