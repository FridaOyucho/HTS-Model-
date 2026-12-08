"""Data preparation stage. Delegates to the existing proven pipeline implementation.
The existing run_pipeline.py currently combines prep and training. Split stage
entry points should be verified against the original GitHub source before use.
"""
from pathlib import Path
import subprocess
import sys
import os

def run_data_prep():

    # Main project folder
    repo = Path("/content/HTS-Model-/hts_pipeline_docker")

    # Google Drive input data
    drive = Path("/content/drive/MyDrive/HTS-Model/data")

    # Input directory expected by data preparation
    raw = repo / "data/raw"
    raw.mkdir(parents=True, exist_ok=True)

    # Connect the four datasets
    files = [
        "eligibility",
        "tests",
        "clients",
        "ActiveEMRSites"
    ]

    for name in files:

        matches = list(drive.rglob(f"{name}*.csv"))

        if not matches:
            raise FileNotFoundError(
                f"{name} not found in Google Drive"
            )

        source = matches[0]
        destination = raw / source.name

        if destination.is_symlink():
            destination.unlink()

        elif destination.exists():
            continue

        os.symlink(source, destination)

        print("Connected:", source.name)

    # Execute data preparation within hts_pipeline_docker
    script = repo / "data_prep/data_prep.py"

    if not script.exists():
        raise FileNotFoundError(
            f"Data preparation script missing: {script}"
        )

    print("\nStarting data preparation...")

    subprocess.run(
        [sys.executable, str(script)],
        cwd=str(repo),
        check=True
    )

    print("\nData preparation completed successfully!")


if __name__ == "__main__":
    run_data_prep()

