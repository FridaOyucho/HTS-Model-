"""Shared inference engine for CLI and API. Technical testing only until validated."""
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd


def load_bundle(artifacts):
    p = Path(artifacts)
    meta = json.loads((p / 'model_metadata.json').read_text())
    model = joblib.load(p / 'best_model.pkl')
    encoder = joblib.load(p / 'feature_encoder.pkl')
    features = meta['raw_feature_columns']
    if hasattr(encoder, 'feature_names_in_') and list(encoder.feature_names_in_) != features:
        raise ValueError('Encoder feature order differs from metadata')
    return model, encoder, meta


def score_dataframe(df, bundle, allow_smoke_cast=False):
    model, encoder, meta = bundle
    features = meta['raw_feature_columns']
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError(f'Missing model inputs: {missing}')
    if df.empty:
        raise ValueError('Input is empty')
    X = df[features].copy()
    if allow_smoke_cast:
        # This reproduces the diagnostic workaround, NOT validated training preprocessing.
        for _, transformer, cols in encoder.transformers_:
            if isinstance(transformer, str):
                continue
            if isinstance(cols, slice):
                names = list(X.columns[cols])
            elif hasattr(cols, '__iter__') and all(isinstance(c, (bool, np.bool_)) for c in cols):
                names = list(X.columns[np.asarray(cols)])
            elif hasattr(cols, '__iter__') and all(isinstance(c, (int, np.integer)) for c in cols):
                names = list(X.columns[list(cols)])
            else:
                names = list(cols)
            steps = list(transformer.named_steps.values()) if hasattr(transformer, 'named_steps') else [transformer]
            is_cat = any(hasattr(step, 'categories_') for step in steps)
            for col in names:
                if is_cat:
                    X[col] = X[col].astype('object').where(X[col].notna(), 'Missing').astype(str)
                else:
                    X[col] = pd.to_numeric(X[col], errors='coerce')
    encoded = encoder.transform(X)
    if encoded.shape[1] != model.n_features_in_:
        raise ValueError('Encoded feature count differs from model')
    proba = np.asarray(model.predict_proba(encoded))[:, 1]
    if not np.isfinite(proba).all():
        raise ValueError('Nonfinite probabilities')
    threshold = float(meta['thresholds']['sensitivity_90'])
    result = df.copy()
    result['HTSProbability'] = proba
    result['SelectedForHTS'] = (proba >= threshold).astype(int)
    result['OperatingThreshold'] = threshold
    result['ModelVersion'] = meta.get('model_version', 'unknown')
    result['PredictionStatus'] = 'SMOKE_TEST_UNVALIDATED' if allow_smoke_cast else 'REQUIRES_EXTERNAL_VALIDATION'
    return result
