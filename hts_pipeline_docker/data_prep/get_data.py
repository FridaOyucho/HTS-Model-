"""Load HTS datasets directly from Google Drive."""

from pathlib import Path
import pandas as pd

# Google Drive folder
DATA_DIR = Path("/content/drive/MyDrive/HTS-Model/data")

def get_data(filename):
    path = DATA_DIR / filename

    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")

    return pd.read_csv(path)


def get_sources():
    files = {
        "eligibility": "eligibility.csv",
        "tests": "tests.csv",
        "clients": "clients.csv",
        "xwalk": "ActiveEMRSites_07152026.csv"
    }

    return {
        name: get_data(filename)
        for name, filename in files.items()
    }


if __name__ == "__main__":
    data = get_sources()

    for name, df in data.items():
        print(f"{name}: {df.shape}")
