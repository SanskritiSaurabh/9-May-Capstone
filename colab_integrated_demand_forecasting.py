# Smart Retail Demand Forecasting - Integrated Google Colab Code
# Copy this file into one Colab notebook and run section by section.

# ============================================================
# 1. Install dependencies
# ============================================================
# In Google Colab, run this first:
# !pip install -q fastapi uvicorn pyngrok nest-asyncio mlflow scikit-learn pandas numpy scipy joblib


# ============================================================
# 2. Imports
# ============================================================
import json
import os
import threading
import time
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import nest_asyncio
import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field
from scipy.stats import chisquare, ks_2samp
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# ============================================================
# 3. Project folders
# ============================================================
Path("data").mkdir(exist_ok=True)
Path("models").mkdir(exist_ok=True)
Path("reports").mkdir(exist_ok=True)
Path("mlruns").mkdir(exist_ok=True)


# ============================================================
# 4. Data ingestion - generate sample retail demand data
# ============================================================
def generate_retail_demand(output_path="data/retail_demand.csv"):
    rng = np.random.default_rng(42)
    products = [f"P{i:03d}" for i in range(1, 21)]
    regions = ["North", "South", "East", "West"]
    dates = pd.date_range("2023-01-01", "2025-12-31", freq="D")

    rows = []
    product_base = {product: rng.integers(40, 180) for product in products}
    region_factor = {
        "North": 1.15,
        "South": 0.95,
        "East": 1.05,
        "West": 0.90,
    }

    for date in dates:
        month = date.month
        weekend_boost = 1.12 if date.dayofweek >= 5 else 1.0
        seasonal_factor = 1.25 if month in [10, 11, 12] else 0.90 if month in [2, 3] else 1.0

        for product in products:
            for region in regions:
                demand = (
                    product_base[product]
                    * region_factor[region]
                    * weekend_boost
                    * seasonal_factor
                    + rng.normal(0, 12)
                )
                rows.append(
                    {
                        "product_id": product,
                        "date": date.strftime("%Y-%m-%d"),
                        "region": region,
                        "demand": max(0, round(demand)),
                    }
                )

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    return df


df = generate_retail_demand()
print("Dataset shape:", df.shape)
df.head()


# ============================================================
# 5. Preprocessing and feature engineering
# ============================================================
REQUIRED_COLUMNS = {"product_id", "date", "region"}
TARGET = "demand"
MODEL_NAME = "smart-retail-demand-forecaster"


def add_date_features(input_df):
    missing = REQUIRED_COLUMNS - set(input_df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")

    result = input_df.copy()
    result["date"] = pd.to_datetime(result["date"], errors="raise")
    result["day_of_week"] = result["date"].dt.dayofweek
    result["month"] = result["date"].dt.month
    result["quarter"] = result["date"].dt.quarter
    result["is_weekend"] = (result["day_of_week"] >= 5).astype(int)
    result["day_of_year"] = result["date"].dt.dayofyear
    result = result.drop(columns=["date"])
    return result


processed_df = add_date_features(df)
processed_df.head()


# ============================================================
# 6. Model training pipeline
# ============================================================
def build_pipeline():
    categorical_features = ["product_id", "region"]
    numeric_features = ["day_of_week", "month", "quarter", "is_weekend", "day_of_year"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("num", "passthrough", numeric_features),
        ]
    )

    model = RandomForestRegressor(
        n_estimators=150,
        max_depth=18,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


# ============================================================
# 7. MLflow tracking, model versioning, training, evaluation
# ============================================================
def train_model(dataframe):
    training_df = add_date_features(dataframe)
    X = training_df.drop(columns=[TARGET])
    y = training_df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
    )

    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("smart-retail-demand-forecasting")

    with mlflow.start_run(run_name="random-forest-demand-model") as run:
        pipeline = build_pipeline()
        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)
        rmse = mean_squared_error(y_test, predictions) ** 0.5
        mae = mean_absolute_error(y_test, predictions)

        mlflow.log_param("model_type", "RandomForestRegressor")
        mlflow.log_param("n_estimators", 150)
        mlflow.log_param("max_depth", 18)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)

        mlflow.sklearn.log_model(
            sk_model=pipeline,
            artifact_path="model",
            registered_model_name=MODEL_NAME,
        )

        local_model_path = "models/latest_model.joblib"
        joblib.dump(pipeline, local_model_path)

        metadata = {
            "run_id": run.info.run_id,
            "model_uri": f"runs:/{run.info.run_id}/model",
            "local_model_path": local_model_path,
            "rmse": rmse,
            "mae": mae,
        }

        with open("models/latest_model.json", "w") as f:
            json.dump(metadata, f, indent=2)

    return pipeline, metadata


model, model_metadata = train_model(df)
print(json.dumps(model_metadata, indent=2))


# Optional: open MLflow UI in Colab
# Run this in a separate Colab cell:
# !mlflow ui --backend-store-uri ./mlruns --host 0.0.0.0 --port 5000


# ============================================================
# 8. Prediction helper
# ============================================================
def predict_demand(product_id, date, region):
    input_df = pd.DataFrame(
        [
            {
                "product_id": product_id,
                "date": date,
                "region": region,
            }
        ]
    )
    features = add_date_features(input_df)
    prediction = model.predict(features)[0]
    return max(0, round(float(prediction), 2))


sample_prediction = predict_demand("P001", "2026-05-10", "North")
print("Sample predicted demand:", sample_prediction)


# ============================================================
# 9. Data drift detection
# ============================================================
def create_drifted_current_data(baseline_df, output_path="data/current_drifted_data.csv"):
    current = baseline_df.copy()
    current["date"] = pd.to_datetime(current["date"])

    # Simulate seasonal demand increase in the current period.
    recent_mask = current["date"] >= "2025-10-01"
    current.loc[recent_mask, "demand"] = (current.loc[recent_mask, "demand"] * 1.35).round()

    # Simulate region distribution shift.
    sample = current.sample(frac=0.35, random_state=42).copy()
    sample["region"] = "North"
    current.update(sample)

    current["date"] = current["date"].dt.strftime("%Y-%m-%d")
    current.to_csv(output_path, index=False)
    return current


def align_category_counts(reference_series, current_series):
    labels = sorted(set(reference_series.dropna().unique()) | set(current_series.dropna().unique()))
    reference_counts = reference_series.value_counts().reindex(labels, fill_value=0) + 1
    current_counts = current_series.value_counts().reindex(labels, fill_value=0) + 1
    current_counts = current_counts * (reference_counts.sum() / current_counts.sum())
    return reference_counts, current_counts


def detect_drift(baseline_df, current_df, p_value_threshold=0.05):
    numeric_columns = ["demand"]
    categorical_columns = ["product_id", "region"]

    report = {
        "threshold": p_value_threshold,
        "drift_detected": False,
        "features": {},
    }

    for column in numeric_columns:
        statistic, p_value = ks_2samp(baseline_df[column], current_df[column])
        drifted = p_value < p_value_threshold
        report["features"][column] = {
            "test": "kolmogorov_smirnov",
            "statistic": float(statistic),
            "p_value": float(p_value),
            "drifted": bool(drifted),
        }
        report["drift_detected"] = report["drift_detected"] or bool(drifted)

    for column in categorical_columns:
        reference_counts, current_counts = align_category_counts(
            baseline_df[column],
            current_df[column],
        )
        statistic, p_value = chisquare(f_obs=current_counts, f_exp=reference_counts)
        drifted = p_value < p_value_threshold
        report["features"][column] = {
            "test": "chi_square",
            "statistic": float(statistic),
            "p_value": float(p_value),
            "drifted": bool(drifted),
        }
        report["drift_detected"] = report["drift_detected"] or bool(drifted)

    with open("reports/drift_report.json", "w") as f:
        json.dump(report, f, indent=2)

    return report


current_df = create_drifted_current_data(df)
drift_report = detect_drift(df, current_df)
print(json.dumps(drift_report, indent=2))


# ============================================================
# 10. FastAPI REST API
# ============================================================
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


@app.get("/health")
def health():
    return {
        "status": "ok",
        "model_uri": model_metadata["model_uri"],
        "rmse": round(model_metadata["rmse"], 4),
        "mae": round(model_metadata["mae"], 4),
    }


@app.post("/predict-demand", response_model=DemandResponse)
def predict_demand_endpoint(payload: DemandRequest):
    started = time.perf_counter()
    try:
        predicted = predict_demand(
            product_id=payload.product_id,
            date=payload.date,
            region=payload.region,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    response_time_ms = round((time.perf_counter() - started) * 1000, 2)
    return DemandResponse(
        product_id=payload.product_id,
        date=payload.date,
        region=payload.region,
        predicted_demand=predicted,
        model_uri=model_metadata["model_uri"],
        response_time_ms=response_time_ms,
    )


# ============================================================
# 11. Test API inside Colab without public hosting
# ============================================================
client = TestClient(app)

test_response = client.post(
    "/predict-demand",
    json={
        "product_id": "P001",
        "date": "2026-05-10",
        "region": "North",
    },
)

print("API status code:", test_response.status_code)
print(json.dumps(test_response.json(), indent=2))


# ============================================================
# 12. Run FastAPI server inside Colab
# ============================================================
def run_api():
    uvicorn.run(app, host="0.0.0.0", port=8000)


nest_asyncio.apply()

# Run this cell when you want the API server to start:
# api_thread = threading.Thread(target=run_api, daemon=True)
# api_thread.start()


# ============================================================
# 13. Optional public URL with ngrok
# ============================================================
# To expose the API outside Colab:
#
# 1. Create a free ngrok account.
# 2. Copy your auth token.
# 3. Run:
#
# from pyngrok import ngrok
# ngrok.set_auth_token("PASTE_YOUR_NGROK_TOKEN_HERE")
# public_url = ngrok.connect(8000)
# print("Public API URL:", public_url)
#
# Then call:
# POST {public_url}/predict-demand
#
# Example JSON:
# {
#   "product_id": "P001",
#   "date": "2026-05-10",
#   "region": "North"
# }


# ============================================================
# 14. Azure explanation summary
# ============================================================
azure_steps = """
Azure deployment approach:

1. Azure Machine Learning Workspace
   - Create an Azure ML workspace.
   - Use it as the MLflow tracking server.
   - Register each trained model version in Azure ML Model Registry.

2. Data storage
   - Store retail_demand.csv in Azure Blob Storage or Azure ML Data Assets.
   - Use scheduled jobs to retrain when new demand data arrives.

3. Training
   - Submit this training code as an Azure ML job.
   - Log RMSE, MAE, parameters, and model artifacts with MLflow.

4. Drift detection
   - Compare baseline training data with latest production data.
   - If p-value is below 0.05, flag drift and retrain the model.

5. Deployment option A: Azure ML Managed Online Endpoint
   - Best MLOps option.
   - Deploy the registered MLflow model.
   - Azure provides HTTPS endpoint, scaling, monitoring, and versioned deployments.

6. Deployment option B: Azure App Service
   - Best simple student-project option.
   - Deploy the FastAPI app.
   - Startup command:
     gunicorn -w 2 -k uvicorn.workers.UvicornWorker -b 0.0.0.0:8000 app:app

7. Monitoring
   - Track response time from the API.
   - Log prediction requests.
   - Periodically run the drift detection section on fresh data.
"""

print(azure_steps)
