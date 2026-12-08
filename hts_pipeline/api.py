"""FastAPI scoring service for controlled development/testing.
Requires HTS_API_KEY; no raw input logging; no public deployment by default.
"""
import os
from functools import lru_cache
from pathlib import Path
from fastapi import FastAPI, HTTPException, Header
from pydantic import BaseModel, Field
import pandas as pd
from predict_core import load_bundle, score_dataframe

app = FastAPI(title='HTS XGBoost Inference', version='0.1.0')

class PredictRequest(BaseModel):
    records: list[dict] = Field(min_length=1, max_length=100)

@lru_cache(maxsize=1)
def bundle():
    return load_bundle(Path(os.environ.get('HTS_ARTIFACT_DIR', '/models')))

@app.get('/health')
def health():
    return {'status': 'ok'}

@app.post('/predict')
def predict(request: PredictRequest, x_api_key: str | None = Header(default=None)):
    import secrets
    expected = os.environ.get('HTS_API_KEY')
    if not expected or not x_api_key or not secrets.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail='Unauthorized')
    try:
        df = pd.DataFrame(request.records)
        scored = score_dataframe(df, bundle(), allow_smoke_cast=False)
        return {'predictions': [
            {'HTSProbability': float(p), 'SelectedForHTS': int(s),
             'OperatingThreshold': float(t)}
            for p,s,t in zip(scored.HTSProbability,scored.SelectedForHTS,scored.OperatingThreshold)
        ], 'note': 'Research/development only; not clinically validated'}
    except (ValueError, TypeError) as exc:
        # Avoid exposing patient values in error messages.
        raise HTTPException(status_code=422, detail='Invalid inference schema or feature values') from exc
