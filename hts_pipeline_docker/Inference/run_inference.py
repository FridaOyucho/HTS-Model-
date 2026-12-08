import argparse,sys
from pathlib import Path
import pandas as pd
from predict_core import load_bundle,score_dataframe

def run_inference(input_file,base,smoke_test=False):
    base=Path(base);input_file=Path(input_file)
    if not input_file.is_file():raise FileNotFoundError(input_file)
    df=pd.read_excel(input_file,sheet_name='Inference Data',engine='openpyxl') if input_file.suffix.lower()=='.xlsx' else pd.read_csv(input_file)
    result=score_dataframe(df,load_bundle(base/'inference_artifacts'),allow_smoke_cast=smoke_test)
    dest=base/'mode2'/'new_hts_scored.csv';dest.parent.mkdir(parents=True,exist_ok=True)
    result.to_csv(dest,index=False)
    print(f'Scored {len(result)} records; {int(result.SelectedForHTS.sum())} flagged. Saved: {dest}')
    return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--input',required=True,type=Path);p.add_argument('--base',required=True,type=Path);p.add_argument('--smoke-test',action='store_true')
    a=p.parse_args();run_inference(a.input,a.base,a.smoke_test)
