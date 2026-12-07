"""HTS Mode 2: inference only, county evaluation and deployment staging.
Run in Colab after Drive is mounted and GitHub repository is available.
No model retraining or changes to existing GitHub scripts.
"""
import argparse
import importlib
import json
import shutil
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

DEFAULT_REPO = Path('/content/HTS-Model-')
DEFAULT_ARTIFACTS = Path('/content/drive/MyDrive/HTS-Model/pipeline_output/inference_artifacts')
DEFAULT_OUTPUT = Path('/content/drive/MyDrive/HTS-Model/pipeline_output/mode2')


def initialize_imports(repo):
    """Map existing source directories to the package names expected by Inference."""
    for package, folder in [('data_prep', repo / 'Data Preparations'),
                            ('model', repo / 'Model')]:
        if not folder.is_dir():
            raise FileNotFoundError(f'Missing GitHub directory: {folder}')
        existing = sys.modules.get(package)
        if existing is not None and not hasattr(existing, '__path__'):
            del sys.modules[package]
        module = types.ModuleType(package)
        module.__path__ = [str(folder)]
        module.__package__ = package
        sys.modules[package] = module
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    importlib.invalidate_caches()
    from Inference.inference_pipeline import run_inference
    return run_inference


def score(source, artifacts, output_path, run_inference, engineered, strict):
    # Original inference output contains identifiers and scores, not county or labels.
    raw = pd.read_csv(source)
    if raw.empty:
        raise ValueError(f'Empty input: {source}')
    scored, report = run_inference(
        source=str(source), artifact_dir=str(artifacts),
        output_path=str(output_path), threshold_name='sensitivity_90',
        input_is_engineered=engineered, strict_schema=strict,
    )
    if len(scored) != len(raw):
        raise ValueError('Inference row count differs from input; cannot align rows safely.')
    # run_inference currently preserves input order; enforce identifier equality too.
    for key in ('SiteCode', 'PatientPk'):
        if key in raw.columns and key in scored.columns:
            a = raw[key].astype('string').fillna('<NA>').reset_index(drop=True)
            b = scored[key].astype('string').fillna('<NA>').reset_index(drop=True)
            if not a.equals(b):
                raise ValueError(f'Inference changed row order or identifiers: {key}')
    result = raw.copy().reset_index(drop=True)
    for col in scored.columns:
        if col not in ('SiteCode', 'PatientPk'):
            result[col] = scored[col].to_numpy()
    return result, report


def check_labels(df, county_col, label_col):
    for col in (county_col, label_col, 'HTSProbability'):
        if col not in df:
            raise ValueError(f'Required column missing: {col}')
    if df[county_col].isna().any():
        raise ValueError(f'Missing county values in {county_col}')
    y = pd.to_numeric(df[label_col], errors='raise')
    if y.isna().any() or not y.isin([0, 1]).all():
        raise ValueError(f'{label_col} must contain binary labels 0 and 1')
    df = df.copy()
    df[label_col] = y.astype(int)
    return df


def threshold_for_sensitivity(group, label_col, target):
    positive = np.sort(group.loc[group[label_col] == 1, 'HTSProbability'].to_numpy())
    if not len(positive):
        raise ValueError('No positive validation records to calibrate threshold')
    required = int(np.ceil(target * len(positive)))
    return float(positive[len(positive) - required])


def make_thresholds(val, county_col, label_col, target, min_positives):
    global_threshold = threshold_for_sensitivity(val, label_col, target)
    rows = []
    for county, group in val.groupby(county_col, dropna=False):
        n_pos = int(group[label_col].sum())
        eligible = n_pos >= min_positives
        rows.append({'county': str(county), 'validation_records': len(group),
                     'validation_positives': n_pos,
                     'threshold': threshold_for_sensitivity(group, label_col, target) if eligible else global_threshold,
                     'source': 'county_validation' if eligible else 'global_validation_fallback'})
    return pd.DataFrame(rows), global_threshold


def apply_thresholds(df, thresholds, global_threshold, county_col):
    mapping = dict(zip(thresholds['county'], thresholds['threshold']))
    result = df.copy()
    result['CountyThreshold'] = result[county_col].astype(str).map(mapping).fillna(global_threshold)
    result['CountySelectedForHTS'] = (result['HTSProbability'] >= result['CountyThreshold']).astype('int8')
    return result


def evaluate(test, county_col, label_col):
    rows = []
    for county, group in test.groupby(county_col):
        y = group[label_col].to_numpy(dtype=int)
        pred = group['CountySelectedForHTS'].to_numpy(dtype=int)
        prob = group['HTSProbability'].to_numpy(dtype=float)
        tp = int(((y == 1) & (pred == 1)).sum())
        fn = int(((y == 1) & (pred == 0)).sum())
        fp = int(((y == 0) & (pred == 1)).sum())
        tn = int(((y == 0) & (pred == 0)).sum())
        rows.append({'county': county, 'records': len(group), 'positives': tp + fn,
                     'threshold': float(group['CountyThreshold'].iloc[0]),
                     'sensitivity': tp/(tp+fn) if tp+fn else np.nan,
                     'specificity': tn/(tn+fp) if tn+fp else np.nan,
                     'precision': tp/(tp+fp) if tp+fp else np.nan,
                     'fraction_flagged': float(pred.mean()),
                     'auprc': average_precision_score(y, prob) if len(np.unique(y)) == 2 else np.nan,
                     'roc_auc': roc_auc_score(y, prob) if len(np.unique(y)) == 2 else np.nan,
                     'TP': tp, 'FP': fp, 'TN': tn, 'FN': fn})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description='Mode 2: HTS inference without retraining')
    parser.add_argument('--new-data', type=Path, required=True, help='New unlabeled HTS CSV')
    parser.add_argument('--validation', type=Path, help='Held-out validation CSV with actual outcome')
    parser.add_argument('--test', type=Path, help='Untouched test CSV with actual outcome')
    parser.add_argument('--county-col', default='County', help='County column in source CSVs')
    parser.add_argument('--label-col', default='FinalTestResult', help='Binary 0/1 actual outcome')
    parser.add_argument('--target-sensitivity', type=float, default=0.90)
    parser.add_argument('--min-county-positives', type=int, default=30)
    parser.add_argument('--repo', type=Path, default=DEFAULT_REPO)
    parser.add_argument('--artifacts', type=Path, default=DEFAULT_ARTIFACTS)
    parser.add_argument('--output-dir', type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument('--engineered', action='store_true', help='Input already has engineered features')
    parser.add_argument('--strict-schema', action='store_true', help='Fail if any expected features are missing')
    args = parser.parse_args()
    if not 0 < args.target_sensitivity <= 1:
        parser.error('--target-sensitivity must be in (0, 1]')
    if args.min_county_positives < 1:
        parser.error('--min-county-positives must be >= 1')
    if bool(args.validation) != bool(args.test):
        parser.error('Provide both --validation and --test, or neither')
    for name in ('best_model.pkl', 'feature_encoder.pkl', 'model_metadata.json'):
        if not (args.artifacts / name).is_file():
            raise FileNotFoundError(args.artifacts / name)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    run_inference = initialize_imports(args.repo)
    thresholds = None
    global_threshold = None
    if args.validation:
        validation, val_report = score(args.validation, args.artifacts, args.output_dir / 'validation_scored.csv', run_inference, args.engineered, args.strict_schema)
        validation = check_labels(validation, args.county_col, args.label_col)
        thresholds, global_threshold = make_thresholds(validation, args.county_col, args.label_col, args.target_sensitivity, args.min_county_positives)
        thresholds.to_csv(args.output_dir / 'county_thresholds.csv', index=False)
        test, test_report = score(args.test, args.artifacts, args.output_dir / 'test_scored.csv', run_inference, args.engineered, args.strict_schema)
        test = check_labels(test, args.county_col, args.label_col)
        test = apply_thresholds(test, thresholds, global_threshold, args.county_col)
        test.to_csv(args.output_dir / 'test_county_scored.csv', index=False)
        evaluate(test, args.county_col, args.label_col).to_csv(args.output_dir / 'county_performance.csv', index=False)
        print('County thresholds selected on validation and evaluated on test.')
    new_data, report = score(args.new_data, args.artifacts, args.output_dir / 'new_hts_scored.csv', run_inference, args.engineered, args.strict_schema)
    if thresholds is not None:
        if args.county_col not in new_data:
            raise ValueError(f'New input missing county column {args.county_col}')
        new_data = apply_thresholds(new_data, thresholds, global_threshold, args.county_col)
        new_data.to_csv(args.output_dir / 'new_hts_county_scored.csv', index=False)
    print(f'Scored {len(new_data)} new HTS records. Output: {args.output_dir}')
    # Staging only: not a live API deployment. Do not copy patient data into release.
    release = args.output_dir / 'deployment_staging'
    release.mkdir(exist_ok=True)
    for name in ('best_model.pkl', 'feature_encoder.pkl', 'model_metadata.json'):
        shutil.copy2(args.artifacts / name, release / name)
    if thresholds is not None:
        thresholds.to_csv(release / 'county_thresholds.csv', index=False)
    (release / 'release_manifest.json').write_text(json.dumps({
        'status': 'staged_not_deployed',
        'repo': str(args.repo), 'inference_package': 'Inference',
        'target_sensitivity': args.target_sensitivity,
        'global_county_fallback': global_threshold,
        'note': 'Requires secured serving environment, validation, audit logging and monitoring.'
    }, indent=2))
    print(f'Deployment artifacts staged at {release}; no production deployment performed.')

if __name__ == '__main__':
    main()
