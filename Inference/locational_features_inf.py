"""Attach the same facility/GIS variables used during HTS model development."""
import pandas as pd


def load_location_features(source):
    return source.copy() if isinstance(source, pd.DataFrame) else pd.read_csv(source)


def add_location_features(data, locations, key="SiteCode", validate="many_to_one"):
    """Left join location features and preserve every inference record."""
    if key not in data.columns or key not in locations.columns:
        raise KeyError(f"{key!r} must exist in both inference and location data.")
    before = len(data)
    result = data.merge(locations.drop_duplicates(key), on=key, how="left", validate=validate)
    if len(result) != before:
        raise RuntimeError("Location join changed the number of inference records.")
    joined_columns = [c for c in locations.columns if c != key]
    missing_location_rows = int(result[joined_columns].isna().all(axis=1).sum()) if joined_columns else 0
    return result, {"records": before, "missing_location_rows": missing_location_rows}
