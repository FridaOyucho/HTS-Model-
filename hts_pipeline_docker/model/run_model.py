"""Model training stage using the existing train_model.py implementation."""
from pathlib import Path
import subprocess,sys

def run_model(repo=Path('/content/HTS-Model-')):
    path=Path(repo)/'hts_pipeline'/'train_model.py'
    if not path.is_file():raise FileNotFoundError(path)
    subprocess.run([sys.executable,str(path)],cwd=str(repo),check=True)
if __name__=='__main__':run_model()
