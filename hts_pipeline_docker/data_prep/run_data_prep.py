"""Data preparation stage. Delegates to the existing proven pipeline implementation.
The existing run_pipeline.py currently combines prep and training. Split stage
entry points should be verified against the original GitHub source before use.
"""
from pathlib import Path
import subprocess,sys

def run_data_prep(repo=Path('/content/HTS-Model-')):
    path=Path(repo)/'hts_pipeline'/'data_prep.py'
    if not path.is_file():raise FileNotFoundError(path)
    subprocess.run([sys.executable,str(path)],cwd=str(repo),check=True)
if __name__=='__main__':run_data_prep()
