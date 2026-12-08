"""Load HTS data from Google Drive; no GIS join or remote database dependency."""
import os
from pathlib import Path
import pandas as pd
DRIVE_BASE=Path(os.environ.get('HTS_DRIVE_INPUT_DIR','/content/drive/MyDrive/HTS-Model'))

def get_data(filename, *, base=DRIVE_BASE, **read_csv_kwargs):
    path=Path(base)/filename
    if not path.is_file():raise FileNotFoundError(f'HTS source missing from Google Drive: {path}')
    if path.suffix.lower() in ('.xlsx','.xls'):
        return pd.read_excel(path,engine='openpyxl',**read_csv_kwargs)
    return pd.read_csv(path,**read_csv_kwargs)

def get_sources(filenames=('eligibility.csv','tests.csv','clients.csv'),base=DRIVE_BASE):
    return {Path(name).stem:get_data(name,base=base) for name in filenames}
