import subprocess
import sys
from pathlib import Path

repo = Path("/content/HTS-Model-/hts_pipeline")

subprocess.run(
    [sys.executable, str(repo / "train_model.py")],
    check=True
)
