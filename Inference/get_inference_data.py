"""Load and validate new HTS records requiring model scores."""
from pathlib import Path
import pandas as pd


def load_inference_data(source, **read_csv_kwargs):
    """Load a CSV file or copy an existing DataFrame."""
    if isinstance(source, pd.DataFrame):
        data = source.copy()
    else:
        path = Path(source)
        if not path.exists():
            raise FileNotFoundError(f"Inference data was not found: {path}")
        data = pd.read_csv(path, **read_csv_kwargs)
    if data.empty:
        raise ValueError("Inference data contains no records.")
    return data


def validate_record_keys(data, id_columns=("SiteCode", "PatientPk")):
    """Check that record identifiers exist; report missing and duplicate keys."""
    available = [column for column in id_columns if column in data.columns]
    if not available:
        raise ValueError(f"None of the expected identifiers are present: {list(id_columns)}")
    duplicate_count = int(data.duplicated(available).sum())
    missing_counts = data[available].isna().sum().astype(int).to_dict()
    return {"identifier_columns": available, "duplicate_keys": duplicate_count,
            "missing_identifiers": missing_counts, "records": len(data)}


def select_unscored_records(data, score_column="HTSProbability"):
    """Optionally remove rows that already have a model score."""
    if score_column not in data.columns:
        return data.copy()
    return data.loc[data[score_column].isna()].copy()
