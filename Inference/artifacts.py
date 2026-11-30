"""Save and load the complete, versioned set of inference artifacts."""
from datetime import datetime, timezone
from pathlib import Path
import json
import joblib

REQUIRED_FILES = {
    "model": "best_model.pkl",
    "encoder": "feature_encoder.pkl",
    "metadata": "model_metadata.json",
}


def save_inference_artifacts(directory, model, encoder, raw_feature_columns,
                             thresholds, model_version, extra_metadata=None):
    """Run after model development so inference exactly reproduces training transforms."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, directory / REQUIRED_FILES["model"])
    joblib.dump(encoder, directory / REQUIRED_FILES["encoder"])
    metadata = {
        "model_version": str(model_version),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "raw_feature_columns": list(raw_feature_columns),
        "thresholds": {str(k): float(v) for k, v in thresholds.items()},
        "positive_class": 1,
    }
    if extra_metadata:
        metadata.update(extra_metadata)
    (directory / REQUIRED_FILES["metadata"]).write_text(json.dumps(metadata, indent=2))
    return metadata


def load_inference_artifacts(directory):
    directory = Path(directory)
    missing = [name for name in REQUIRED_FILES.values() if not (directory / name).exists()]
    if missing:
        raise FileNotFoundError(
            "Missing inference artifacts: " + ", ".join(missing) +
            ". Export the model, fitted encoder, feature schema and frozen thresholds after training."
        )
    model = joblib.load(directory / REQUIRED_FILES["model"])
    encoder = joblib.load(directory / REQUIRED_FILES["encoder"])
    metadata = json.loads((directory / REQUIRED_FILES["metadata"]).read_text())
    return model, encoder, metadata
