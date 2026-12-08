"""Reliable full orchestration: use the previously successful run_pipeline.py,
then score using the inference module. No duplicate prep/training invocation.
"""
import argparse,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def run_training(repo):
    path=repo/'hts_pipeline'/'run_pipeline.py'
    if not path.is_file():raise FileNotFoundError(path)
    subprocess.run([sys.executable,str(path)],cwd=str(repo),check=True)

def run_inference(args):
    cmd=[sys.executable,str(ROOT/'inference'/'run_inference.py'), '--input',str(args.input),'--base',str(args.base)]
    if args.smoke_test:cmd.append('--smoke-test')
    subprocess.run(cmd,check=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--mode',choices=['training','inference','all'],default='inference')
    p.add_argument('--repo',type=Path,default=Path('/content/HTS-Model-'))
    p.add_argument('--base',type=Path,default=Path('/content/drive/MyDrive/HTS-Model/pipeline_output'))
    p.add_argument('--input',type=Path,default=Path('/content/drive/MyDrive/HTS-Model/pipeline_output/HTS Data.xlsx'))
    p.add_argument('--smoke-test',action='store_true')
    args=p.parse_args()
    if args.mode in ('training','all'):run_training(args.repo)
    if args.mode in ('inference','all'):run_inference(args)
if __name__=='__main__':main()
