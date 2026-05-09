import json
import os
import time
from pathlib import Path

import joblib
import mlflow.pyfunc
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.features import add_date_features


app = FastAPI(title="Smart Retail Demand Forecasting API", version="1.0.0")


class DemandRequest(BaseModel):
    product_id: str = Field(..., examples=["P001"])
    date: str = Field(..., pattern=r"^\d{4}-\d{2}-\d{2}$", examples=["2026-05-10"])
    region: str = Field(..., examples=["North"])


class DemandResponse(BaseModel):
    product_id: str
    date: str
    region: str
    predicted_demand: float
    model_uri: str
    response_time_ms: float


def _load_model():
    model_uri = os.getenv("MODEL_URI")
    if model_uri:
        return mlflow.pyfunc.load_model(model_uri), model_uri, "mlflow"

    metadata_path = Path("models/latest_model.json")
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        local_path = metadata.get("local_model_path", "models/latest_model.joblib")
        return joblib.load(local_path), metadata.get("model_uri", local_path), "sklearn"

    fallback = Path("models/latest_model.joblib")
    if fallback.exists():
        return joblib.load(fallback), str(fallback), "sklearn"

    raise RuntimeError("No trained model found. Run: python src/train.py --data data/retail_demand.csv")


MODEL, MODEL_URI, MODEL_FLAVOR = _load_model()


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model_uri": MODEL_URI, "model_flavor": MODEL_FLAVOR}


@app.post("/predict-demand", response_model=DemandResponse)
def predict_demand(payload: DemandRequest) -> DemandResponse:
    started = time.perf_counter()
    try:
        raw = pd.DataFrame([payload.model_dump()])
        features = add_date_features(raw)
        prediction = MODEL.predict(features)
        predicted_demand = max(0.0, float(prediction[0]))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    elapsed_ms = round((time.perf_counter() - started) * 1000, 2)
    return DemandResponse(
        product_id=payload.product_id,
        date=payload.date,
        region=payload.region,
        predicted_demand=round(predicted_demand, 2),
        model_uri=MODEL_URI,
        response_time_ms=elapsed_ms,
    )
