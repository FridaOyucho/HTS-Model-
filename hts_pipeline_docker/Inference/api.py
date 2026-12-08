"""API in the style of the supplied api.py: ppk, sc, start_date, end_date.
This endpoint requires a separately configured, authorized data source to look up
records by ppk/sc; it does NOT fabricate patient features.
"""
import os,sys
from pathlib import Path
from fastapi import FastAPI,HTTPException,Header
from pydantic import BaseModel
from typing import Optional
from functools import lru_cache
import pandas as pd
from predict_core import load_bundle,score_dataframe
app=FastAPI(title='HTS Inference API')
class InferenceRequest(BaseModel):
    ppk:str
    sc:str
    start_date:Optional[str]=None
    end_date:Optional[str]=None

@lru_cache(maxsize=1)
def bundle():
    return load_bundle(Path(os.environ.get('HTS_ARTIFACT_DIR','/models')))

@app.get('/health')
def health():return {'status':'ok'}

@app.post('/inference')
def inference(request:InferenceRequest,x_api_key:str|None=Header(default=None)):
    import secrets
    secret=os.environ.get('HTS_API_KEY')
    if not secret or not x_api_key or not secrets.compare_digest(secret,x_api_key):
        raise HTTPException(status_code=401,detail='Unauthorized')
    # A production API must fetch the correct source encounter from an approved
    # connector. ppk/sc alone do not supply the 42 model input features.
    raise HTTPException(status_code=501,detail='Patient data lookup connector not configured')

class BatchRequest(BaseModel):
    records:list[dict]

@app.post('/predict')
def predict(request:BatchRequest,x_api_key:str|None=Header(default=None)):
    import secrets
    secret=os.environ.get('HTS_API_KEY')
    if not secret or not x_api_key or not secrets.compare_digest(secret,x_api_key):
        raise HTTPException(status_code=401,detail='Unauthorized')
    if not 1<=len(request.records)<=100:raise HTTPException(status_code=422,detail='Expected 1 to 100 records')
    try:
        df=pd.DataFrame(request.records)
        result=score_dataframe(df,bundle(),allow_smoke_cast=False)
        return {'result':[{'HTSProbability':float(p),'SelectedForHTS':int(s)} for p,s in zip(result.HTSProbability,result.SelectedForHTS)]}
    except (ValueError,TypeError) as exc:
        raise HTTPException(status_code=422,detail='Invalid model feature schema or values') from exc
