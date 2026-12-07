"""
run_pipeline.py  -  run the whole HTS pipeline in one go
=========================================================
    python run_pipeline.py                       # download from Drive, prepare data, train, evaluate
    python run_pipeline.py --skip-download       # use CSVs already in data/raw
    python run_pipeline.py --raw-dir /path/csvs  # use CSVs from another folder

Keep data_prep.py, train_model.py and run_pipeline.py in the same folder.
"""
import argparse
import sys
import time
from pathlib import Path

try:
    HERE = Path(__file__).resolve().parent
except NameError:  # pasted into a notebook cell
    HERE = Path.cwd()
sys.path.insert(0, str(HERE))

DRIVE_FOLDER_URL = "https://drive.google.com/drive/folders/1ZIGWh3Eo-JTWfhL7jVB5EaBo-4EOq-nK"
REQUIRED_PREFIXES = ["eligibility", "tests", "clients", "ActiveEMRSites"]


def download_from_drive(url, raw_dir):
    try:
        import gdown
    except ImportError:
        raise SystemExit("gdown is missing. Run:  pip install gdown")
    raw_dir.mkdir(parents=True, exist_ok=True)
    print(f"[pipeline] Downloading Google Drive folder to {raw_dir} ...", flush=True)
    gdown.download_folder(url=url, output=str(raw_dir), quiet=False, use_cookies=False)


def check_inputs(raw_dir):
    csvs = [p.name for p in raw_dir.rglob("*.csv")]
    missing = [p for p in REQUIRED_PREFIXES
               if not any(n.lower().startswith(p.lower()) for n in csvs)]
    if missing:
        raise SystemExit(f"Missing input files starting with {missing} in {raw_dir}. "
                         f"Found: {csvs}. Make sure the Drive folder is shared as "
                         f"'Anyone with the link' or use --raw-dir.")


def main():
    parser = argparse.ArgumentParser(description="HTS model pipeline")
    parser.add_argument("--drive-url", default=DRIVE_FOLDER_URL)
    parser.add_argument("--base-dir", default=str(HERE), help="where data/, models/ and outputs/ are created")
    parser.add_argument("--raw-dir", default=None, help="folder with the raw CSVs (skips the Drive download)")
    parser.add_argument("--skip-download", action="store_true")
    parser.add_argument("--fix-known-bugs", action="store_true",
                        help="also clean KnownStatusPartner from its own values (the notebook copies UnknownStatusPartner)")
    args, _ = parser.parse_known_args()  # tolerant of Jupyter/Colab extra arguments

    base = Path(args.base_dir)
    raw_dir = Path(args.raw_dir) if args.raw_dir else base / "data" / "raw"
    processed_dir, models_dir, outputs_dir = base / "data" / "processed", base / "models", base / "outputs"

    import data_prep
    import train_model
    if args.fix_known_bugs:
        data_prep.PRESERVE_NOTEBOOK_LOGIC = False

    start = time.perf_counter()
    print("=== STEP 1/3: Get data ===", flush=True)
    if not args.raw_dir and not args.skip_download:
        download_from_drive(args.drive_url, raw_dir)
    check_inputs(raw_dir)

    print("=== STEP 2/3: Data preparation ===", flush=True)
    data_prep.run(raw_dir, processed_dir)

    print("=== STEP 3/3: Model training and evaluation ===", flush=True)
    train_model.run(processed_dir, models_dir, outputs_dir)

    print(f"=== PIPELINE COMPLETE in {(time.perf_counter() - start) / 60:.1f} min ===")
    print(f"Models:  {models_dir}\nResults: {outputs_dir}")


if __name__ == "__main__":
    main()
