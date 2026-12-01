"""Optional FastAPI interface. Install FastAPI and Uvicorn only when deploying an API."""
import os
import pandas as pd
from .inference_pipeline import run_inference

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel
except ImportError:  # Core batch inference does not depend on FastAPI.
    FastAPI = None

ARTIFACT_DIR = os.getenv("HTS_ARTIFACT_DIR", "artifacts")

if FastAPI is not None:
    app = FastAPI(title="HTS Positivity Model API", version="1.0.0")

    class InferenceRequest(BaseModel):
        records: list[dict]
        threshold_name: str = "sensitivity_90"

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.post("/predict")
    def predict(request: InferenceRequest):
        try:
            output, report = run_inference(
                pd.DataFrame(request.records), ARTIFACT_DIR,
                threshold_name=request.threshold_name,
            )
            serializable = output.assign(ScoredAtUTC=output["ScoredAtUTC"].astype(str))
            return {"predictions": serializable.to_dict(orient="records"), "report": report}
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
else:
    app = None
