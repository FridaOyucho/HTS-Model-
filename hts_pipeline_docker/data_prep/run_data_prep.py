"""Data preparation stage. Delegates to the existing proven pipeline implementation.
The existing run_pipeline.py currently combines prep and training. Split stage
entry points should be verified against the original GitHub source before use.
"""
from pathlib import Path
import subprocess
import sys
import os


def run_data_prep():

    # GitHub repository
    repo = Path("/content/HTS-Model-/hts_pipeline_docker")

    # Google Drive input folder
    drive = Path("/content/drive/MyDrive/HTS-Model/data")

    # Directory expected by existing data preparation
    raw = repo / "hts_pipeline/data/raw"
    raw.mkdir(parents=True, exist_ok=True)

    # Required HTS datasets
    files = [
        "eligibility",
        "tests",
        "clients",
        "xwalk"
    ]

    # Connect Google Drive files
    for name in files:

        matches = list(drive.rglob(f"{name}*.csv"))

        if not matches:
            raise FileNotFoundError(
                f"{name} not found in Google Drive"
            )

        if len(matches) > 1:
            raise ValueError(
                f"Multiple files found for {name}: {matches}"
            )

        source = matches[0]
        destination = raw / source.name

        if destination.is_symlink():
            destination.unlink()

        elif destination.exists():
            print(f"Already available: {destination.name}")
            continue

        os.symlink(source, destination)

        print(f"Connected: {source.name}")

    # Run existing data preparation script
    script = repo / "hts_pipeline/data_prep.py"

    print("\nStarting HTS data preparation...")

    subprocess.run(
        [sys.executable, str(script)],
        cwd=str(repo),
        check=True
    )

    print("\nData preparation completed successfully!")


if __name__ == "__main__":
    run_data_prep()
