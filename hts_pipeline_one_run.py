"""Single entry point for the three existing HTS stages.
--mode prep: execute existing data_prep.py
--mode train: execute existing train_model.py
--mode inference: score new model-ready records with saved model
--mode all: prep -> train -> inference
Default inference reuses the already-trained model.
"""
import argparse
import subprocess
import sys
from pathlib import Path
import pandas as pd
from predict_core import load_bundle, score_dataframe

DEFAULT_BASE = Path('/content/drive/MyDrive/HTS-Model/pipeline_output')

def run_script(path, repo):
    if not path.is_file():
        raise FileNotFoundError(f'Missing existing pipeline script: {path}')
    print(f'Executing {path.name}...', flush=True)
    subprocess.run([sys.executable, str(path)], cwd=str(repo), check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['prep','train','inference','all'], default='inference')
    ap.add_argument('--repo', type=Path, default=Path('/content/HTS-Model-'))
    ap.add_argument('--base', type=Path, default=DEFAULT_BASE)
    ap.add_argument('--input', type=Path, help='New model-ready CSV or Excel for inference')
    ap.add_argument('--output', type=Path, help='Scored CSV destination')
    ap.add_argument('--smoke-test', action='store_true', help='Allow previous unvalidated categorical conversion')
    args = ap.parse_args()
    folder = args.repo / 'hts_pipeline'
    if args.mode in ('prep','all'):
        run_script(folder / 'data_prep.py', args.repo)
    if args.mode in ('train','all'):
        run_script(folder / 'train_model.py', args.repo)
    if args.mode in ('inference','all'):
        artifacts = args.base / 'inference_artifacts'
        input_path = args.input or args.base / 'HTS Data.xlsx'
        output_path = args.output or args.base / 'mode2' / 'new_hts_scored.csv'
        if not input_path.is_file():
            raise FileNotFoundError(input_path)
        df = (pd.read_excel(input_path, sheet_name='Inference Data', engine='openpyxl')
              if input_path.suffix.lower() == '.xlsx' else pd.read_csv(input_path))
        result = score_dataframe(df, load_bundle(artifacts), allow_smoke_cast=args.smoke_test)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(output_path, index=False)
        print(f'Scored {len(result)} records; {int(result.SelectedForHTS.sum())} flagged. Saved: {output_path}')
        if args.smoke_test:
            print('WARNING: synthetic data / categorical workaround; not for clinical use.')

if __name__ == '__main__':
    main()
