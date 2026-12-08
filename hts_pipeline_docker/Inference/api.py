import os
import secrets
from pathlib import Path
from functools import lru_cache

import pandas as pd
from fastapi import FastAPI, HTTPException, Header
from pydantic import BaseModel, Field

from predict_core import load_bundle, score_dataframe


app = FastAPI(title="HTS Prediction API", version="1.0")


# Request models
class InferenceRequest(BaseModel):
    ppk: str
    sc: str
    start_date: str | None = None
    end_date: str | None = None


class PredictionRequest(BaseModel):
    records: list[dict] = Field(min_length=1, max_length=100)


# Load trained model
@lru_cache(maxsize=1)
def get_model():
    artifacts = Path(
        os.getenv("HTS_ARTIFACT_DIR", "/models")
    )
    return load_bundle(artifacts)


# API authentication
def authenticate(api_key):
    secret = os.getenv("HTS_API_KEY")

    if not secret or not api_key or not secrets.compare_digest(secret, api_key):
        raise HTTPException(
            status_code=401,
            detail="Unauthorized"
        )


# Check API status
@app.get("/health")
def health():
    return {"status": "ok"}


# Predict using supplied HTS records
@app.post("/predict")
def predict(
    request: PredictionRequest,
    x_api_key: str | None = Header(default=None)
):
    authenticate(x_api_key)

    try:
        df = pd.DataFrame(request.records)

        result = score_dataframe(
            df,
            get_model(),
            allow_smoke_cast=False
        )

        return {
            "total_records": len(result),
            "predictions": [
                {
                    "HTSProbability": float(row.HTSProbability),
                    "SelectedForHTS": int(row.SelectedForHTS),
                    "OperatingThreshold": float(row.OperatingThreshold),
                    "PredictionStatus": row.PredictionStatus
                }
                for row in result.itertuples()
            ]
        }

    except (ValueError, TypeError) as error:
        raise HTTPException(
            status_code=422,
            detail=str(error)
        )


# Future integration with patient database
@app.post("/inference")
def inference(
    request: InferenceRequest,
    x_api_key: str | None = Header(default=None)
):
    authenticate(x_api_key)

    raise HTTPException(
        status_code=501,
        detail="Patient data lookup connector not configured"
    )
