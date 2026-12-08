"""Run once in Colab after cloning the GitHub repository.
Copies original working scripts into the new modular folder structure.
Does not replace existing scripts or create substitute feature engineering.
"""
from pathlib import Path
import shutil
repo=Path('/content/HTS-Model-')
if not repo.is_dir():raise FileNotFoundError(repo)
root=Path(__file__).resolve().parent
for target,source in [('data_prep','Data Preparations'),('model','Model')]:
    src=repo/source
    if not src.is_dir():raise FileNotFoundError(f'Missing original modules: {src}')
    for f in src.glob('*.py'):
        dest=root/target/f.name
        if not dest.exists():shutil.copy2(f,dest)
    (root/target/'__init__.py').touch(exist_ok=True)
    print('Copied original modules from',src)
for srcname,target in [('data_prep.py','data_prep/original_pipeline_data_prep.py'),('train_model.py','model/original_pipeline_train_model.py'),('run_pipeline.py','run_training_pipeline.py')]:
    src=repo/'hts_pipeline'/srcname
    if src.is_file():
        dst=root/target
        if not dst.exists():shutil.copy2(src,dst)
print('Setup complete. Original source scripts preserved.')
