import os, subprocess, sys
from pathlib import Path

drive = Path("/content/drive/MyDrive/HTS-Model/data")
repo = Path("/content/HTS-Model-/hts_pipeline")
raw = repo / "data/raw"
raw.mkdir(parents=True, exist_ok=True)

for name in ["eligibility", "tests", "clients", "ActiveEMRSites_07152026"]:
    file = next(drive.rglob(f"{name}*.csv"))
    link = raw / file.name
    link.unlink(missing_ok=True)
    os.symlink(file, link)

subprocess.run([sys.executable, str(repo / "data_prep.py")], check=True)
