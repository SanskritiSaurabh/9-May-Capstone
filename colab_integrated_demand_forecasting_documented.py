# Smart Retail Demand Forecasting System
# Integrated, documented Google Colab version
#
# Scenario:
# A retail company wants to forecast product demand by product, date, and region
# so inventory teams can reduce stockouts and overstocking.
#
# This notebook-style script demonstrates:
# 1. Data ingestion
# 2. Data validation
# 3. Feature engineering
# 4. Time-aware model training
# 5. Evaluation with RMSE and MAE
# 6. MLflow experiment tracking and model versioning
# 7. Data drift detection
# 8. Secure and validated FastAPI prediction endpoint
# 9. Local API testing inside Colab
# 10. Optional public API exposure with ngrok
#
# In Google Colab, copy this file into a notebook and run section by section.


# ============================================================
# 1. Install dependencies in Google Colab
# ============================================================
# Run this in the first Colab cell:
#
# !pip install -q fastapi uvicorn pyngrok nest-asyncio mlflow scikit-learn pandas numpy scipy joblib


# ============================================================
# 2. Imports
# ============================================================
import json
import logging
import threading
import time
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Literal

import joblib
import mlflow
import mlflow.sklearn
import nest_asyncio
import numpy as np
import pandas as pd
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from pydantic import BaseModel, ConfigDict, Field, field_validator
from scipy.stats import chisquare, ks_2samp
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


# ============================================================
# 3. Logging and configuration
# ============================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("retail-demand-forecasting")


@dataclass(frozen=True)
class ProjectConfig:
    """Central configuration for reproducibility and clarity."""

    random_seed: int = 42
    data_path: str = "data/retail_demand.csv"
    drifted_data_path: str = "data/current_drifted_data.csv"
    model_path: str = "models/latest_model.joblib"
    metadata_path: str = "models/latest_model.json"
    drift_report_path: str = "reports/drift_report.json"
    mlflow_tracking_uri: str = "file:./mlruns"
    mlflow_experiment_name: str = "smart-retail-demand-forecasting"
    registered_model_name: str = "smart-retail-demand-forecaster"
    test_fraction: float = 0.20
    drift_p_value_threshold: float = 0.05
    min_prediction_date: date = date(2023, 1, 1)
    max_prediction_date: date = date(2027, 12, 31)


CONFIG = ProjectConfig()

PRODUCT_IDS = [f"P{i:03d}" for i in range(1, 21)]
REGIONS = ["North", "South", "East", "West"]
TARGET = "demand"
REQUIRED_COLUMNS = {"product_id", "date", "region"}

for folder in ["data", "models", "reports", "mlruns"]:
    Path(folder).mkdir(exist_ok=True)


# ============================================================
# 4. Data ingestion
# ============================================================
def generate_retail_demand(output_path: str = CONFIG.data_path) -> pd.DataFrame:
    """
    Generate a realistic synthetic demand dataset.

    Real projects would replace this function with ingestion from:
    - CSV files
    - SQL databases
    - Azure Blob Storage
    - Data warehouse tables

    The generated data includes:
    - Product-level base demand
    - Region-level demand differences
    - Weekend demand changes
    - Seasonal demand changes
    - Random noise
    """
    rng = np.random.default_rng(CONFIG.random_seed)
    dates = pd.date_range("2023-01-01", "2025-12-31", freq="D")

    product_base = {product: rng.integers(40, 180) for product in PRODUCT_IDS}
    region_factor = {
        "North": 1.15,
        "South": 0.95,
        "East": 1.05,
        "West": 0.90,
    }

    rows = []
    for current_date in dates:
        month = current_date.month
        weekend_boost = 1.12 if current_date.dayofweek >= 5 else 1.0
        seasonal_factor = 1.25 if month in [10, 11, 12] else 0.90 if month in [2, 3] else 1.0

        for product_id in PRODUCT_IDS:
            for region in REGIONS:
                demand = (
                    product_base[product_id]
                    * region_factor[region]
                    * weekend_boost
                    * seasonal_factor
                    + rng.normal(0, 12)
                )
                rows.append(
                    {
                        "product_id": product_id,
                        "date": current_date.strftime("%Y-%m-%d"),
                        "region": region,
                        "demand": max(0, round(demand)),
                    }
                )

    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    logger.info("Generated dataset with %s rows at %s", len(df), output_path)
    return df


def load_demand_data(path: str) -> pd.DataFrame:
    """Load demand data and run schema validation."""
    df = pd.read_csv(path)
    validate_training_dataframe(df)
    return df


# ============================================================
# 5. Data validation and preprocessing
# ============================================================
def validate_training_dataframe(df: pd.DataFrame) -> None:
    """
    Validate training data before using it.

    Strong validation prevents silent model quality issues caused by bad data.
    """
    required = REQUIRED_COLUMNS | {TARGET}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Training data is missing required columns: {sorted(missing)}")

    if df.empty:
        raise ValueError("Training data is empty.")

    invalid_regions = sorted(set(df["region"]) - set(REGIONS))
    if invalid_regions:
        raise ValueError(f"Unknown regions found: {invalid_regions}")

    invalid_products = sorted(set(df["product_id"]) - set(PRODUCT_IDS))
    if invalid_products:
        raise ValueError(f"Unknown product IDs found: {invalid_products[:10]}")

    parsed_dates = pd.to_datetime(df["date"], errors="coerce")
    if parsed_dates.isna().any():
        raise ValueError("Some rows contain invalid dates.")

    if (df[TARGET] < 0).any():
        raise ValueError("Demand must be non-negative.")


def add_date_features(input_df: pd.DataFrame) -> pd.DataFrame:
    """
    Convert raw date into model-friendly calendar features.

    Cyclical features help the model understand that December and January are
    close together in time, even though their month numbers are 12 and 1.
    """
    missing = REQUIRED_COLUMNS - set(input_df.columns)
    if missing:
        raise ValueError(f"Input data is missing required columns: {sorted(missing)}")

    result = input_df.copy()
    result["date"] = pd.to_datetime(result["date"], errors="raise")
    result["day_of_week"] = result["date"].dt.dayofweek
    result["month"] = result["date"].dt.month
    result["quarter"] = result["date"].dt.quarter
    result["is_weekend"] = (result["day_of_week"] >= 5).astype(int)
    result["day_of_year"] = result["date"].dt.dayofyear

    result["month_sin"] = np.sin(2 * np.pi * result["month"] / 12)
    result["month_cos"] = np.cos(2 * np.pi * result["month"] / 12)
    result["day_of_year_sin"] = np.sin(2 * np.pi * result["day_of_year"] / 365)
    result["day_of_year_cos"] = np.cos(2 * np.pi * result["day_of_year"] / 365)

    result = result.drop(columns=["date"])
    return result


# ============================================================
# 6. Model pipeline
# ============================================================
def build_pipeline() -> Pipeline:
    """
    Build a complete preprocessing + regression pipeline.

    Keeping preprocessing inside the pipeline is important for deployment,
    because the API uses the exact same transformations as training.
    """
    categorical_features = ["product_id", "region"]
    numeric_features = [
        "day_of_week",
        "month",
        "quarter",
        "is_weekend",
        "day_of_year",
        "month_sin",
        "month_cos",
        "day_of_year_sin",
        "day_of_year_cos",
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("numeric", "passthrough", numeric_features),
        ]
    )

    regressor = RandomForestRegressor(
        n_estimators=180,
        max_depth=20,
        min_samples_leaf=2,
        random_state=CONFIG.random_seed,
        n_jobs=-1,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", regressor),
        ]
    )


def time_based_train_test_split(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split data chronologically instead of randomly.

    Forecasting projects should evaluate on future-like data. A random split can
    leak time patterns and make metrics look better than real production results.
    """
    sorted_df = df.copy()
    sorted_df["date"] = pd.to_datetime(sorted_df["date"])
    sorted_df = sorted_df.sort_values("date").reset_index(drop=True)

    split_index = int(len(sorted_df) * (1 - CONFIG.test_fraction))
    train_df = sorted_df.iloc[:split_index].copy()
    test_df = sorted_df.iloc[split_index:].copy()

    train_df["date"] = train_df["date"].dt.strftime("%Y-%m-%d")
    test_df["date"] = test_df["date"].dt.strftime("%Y-%m-%d")
    return train_df, test_df


# ============================================================
# 7. Training, evaluation, MLflow tracking, and versioning
# ============================================================
def train_model(raw_df: pd.DataFrame) -> tuple[Pipeline, dict]:
    """
    Train the model, evaluate it, save artifacts, and log everything to MLflow.

    MLflow provides model versioning by storing each run with:
    - Parameters
    - Metrics
    - Model artifacts
    - Run ID
    """
    validate_training_dataframe(raw_df)

    train_df, test_df = time_based_train_test_split(raw_df)

    train_features = add_date_features(train_df)
    test_features = add_date_features(test_df)

    X_train = train_features.drop(columns=[TARGET])
    y_train = train_features[TARGET]
    X_test = test_features.drop(columns=[TARGET])
    y_test = test_features[TARGET]

    mlflow.set_tracking_uri(CONFIG.mlflow_tracking_uri)
    mlflow.set_experiment(CONFIG.mlflow_experiment_name)

    with mlflow.start_run(run_name="random-forest-demand-model") as run:
        pipeline = build_pipeline()
        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)
        rmse = mean_squared_error(y_test, predictions) ** 0.5
        mae = mean_absolute_error(y_test, predictions)

        mlflow.log_param("model_type", "RandomForestRegressor")
        mlflow.log_param("n_estimators", 180)
        mlflow.log_param("max_depth", 20)
        mlflow.log_param("split_strategy", "time_based")
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("mae", mae)

        input_example = X_test.head(2)
        mlflow.sklearn.log_model(
            sk_model=pipeline,
            artifact_path="model",
            input_example=input_example,
            registered_model_name=CONFIG.registered_model_name,
        )

        joblib.dump(pipeline, CONFIG.model_path)

        metadata = {
            "run_id": run.info.run_id,
            "model_uri": f"runs:/{run.info.run_id}/model",
            "local_model_path": CONFIG.model_path,
            "rmse": float(rmse),
            "mae": float(mae),
            "trained_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "split_strategy": "time_based",
        }

        Path(CONFIG.metadata_path).write_text(json.dumps(metadata, indent=2))

    logger.info("Training complete. RMSE=%.4f MAE=%.4f", rmse, mae)
    return pipeline, metadata


# Run data generation and training.
df = generate_retail_demand()
model, model_metadata = train_model(df)
print(json.dumps(model_metadata, indent=2))


# ============================================================
# 8. Prediction helper
# ============================================================
def predict_demand(product_id: str, prediction_date: str, region: str) -> float:
    """Generate one demand prediction using the trained model."""
    input_df = pd.DataFrame(
        [
            {
                "product_id": product_id,
                "date": prediction_date,
                "region": region,
            }
        ]
    )
    features = add_date_features(input_df)
    prediction = model.predict(features)[0]
    return max(0.0, round(float(prediction), 2))


print("Sample predicted demand:", predict_demand("P001", "2026-05-10", "North"))


# ============================================================
# 9. Data drift detection
# ============================================================
def create_drifted_current_data(
    baseline_df: pd.DataFrame,
    output_path: str = CONFIG.drifted_data_path,
) -> pd.DataFrame:
    """
    Create simulated current data with drift.

    In a real project, current_df would come from recent production transactions.
    Here we intentionally increase late-year demand and shift some region values
    so the drift detector has something meaningful to find.
    """
    current_df = baseline_df.copy()
    current_df["date"] = pd.to_datetime(current_df["date"])

    recent_mask = current_df["date"] >= "2025-10-01"
    current_df.loc[recent_mask, TARGET] = (current_df.loc[recent_mask, TARGET] * 1.35).round()

    shifted_sample = current_df.sample(frac=0.35, random_state=CONFIG.random_seed).copy()
    shifted_sample["region"] = "North"
    current_df.update(shifted_sample)

    current_df["date"] = current_df["date"].dt.strftime("%Y-%m-%d")
    current_df.to_csv(output_path, index=False)
    return current_df


def align_category_counts(reference_series: pd.Series, current_series: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Align categorical counts before running chi-square drift test."""
    labels = sorted(set(reference_series.dropna().unique()) | set(current_series.dropna().unique()))
    reference_counts = reference_series.value_counts().reindex(labels, fill_value=0) + 1
    current_counts = current_series.value_counts().reindex(labels, fill_value=0) + 1
    current_counts = current_counts * (reference_counts.sum() / current_counts.sum())
    return reference_counts, current_counts


def detect_drift(
    baseline_df: pd.DataFrame,
    current_df: pd.DataFrame,
    p_value_threshold: float = CONFIG.drift_p_value_threshold,
) -> dict:
    """
    Detect drift between baseline training data and current production-like data.

    Tests used:
    - Kolmogorov-Smirnov test for numeric demand distribution
    - Chi-square test for categorical product and region distribution

    If p-value < threshold, drift is flagged.
    """
    validate_training_dataframe(baseline_df)
    validate_training_dataframe(current_df)

    report = {
        "threshold": p_value_threshold,
        "drift_detected": False,
        "features": {},
    }

    numeric_columns = [TARGET]
    categorical_columns = ["product_id", "region"]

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

    Path(CONFIG.drift_report_path).write_text(json.dumps(report, indent=2))
    logger.info("Drift detection complete. Drift detected=%s", report["drift_detected"])
    return report


current_df = create_drifted_current_data(df)
drift_report = detect_drift(df, current_df)
print(json.dumps(drift_report, indent=2))


# ============================================================
# 10. FastAPI app with security-minded validation
# ============================================================
app = FastAPI(
    title="Smart Retail Demand Forecasting API",
    version="2.0.0",
    description="Predicts retail product demand using a versioned ML model.",
)


class DemandRequest(BaseModel):
    """
    API request schema.

    Security and clarity choices:
    - extra='forbid' rejects unexpected JSON fields
    - regex restricts product_id format
    - Literal restricts region values
    - date range validation prevents unreasonable inputs
    """

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    product_id: str = Field(
        ...,
        pattern=r"^P\d{3}$",
        examples=["P001"],
        description="Product ID in format P001 to P020.",
    )
    date: str = Field(
        ...,
        pattern=r"^\d{4}-\d{2}-\d{2}$",
        examples=["2026-05-10"],
        description="Prediction date in YYYY-MM-DD format.",
    )
    region: Literal["North", "South", "East", "West"] = Field(
        ...,
        examples=["North"],
        description="Sales region.",
    )

    @field_validator("product_id")
    @classmethod
    def validate_product_id(cls, value: str) -> str:
        if value not in PRODUCT_IDS:
            raise ValueError(f"product_id must be one of {PRODUCT_IDS[0]} to {PRODUCT_IDS[-1]}")
        return value

    @field_validator("date")
    @classmethod
    def validate_prediction_date(cls, value: str) -> str:
        parsed = datetime.strptime(value, "%Y-%m-%d").date()
        if parsed < CONFIG.min_prediction_date or parsed > CONFIG.max_prediction_date:
            raise ValueError(
                f"date must be between {CONFIG.min_prediction_date} and {CONFIG.max_prediction_date}"
            )
        return value


class DemandResponse(BaseModel):
    """API response schema."""

    product_id: str
    date: str
    region: str
    predicted_demand: float
    model_uri: str
    rmse: float
    mae: float
    response_time_ms: float


@app.get("/health")
def health() -> dict:
    """Health check endpoint for deployment monitoring."""
    return {
        "status": "ok",
        "model_uri": model_metadata["model_uri"],
        "rmse": round(model_metadata["rmse"], 4),
        "mae": round(model_metadata["mae"], 4),
    }


@app.post("/predict-demand", response_model=DemandResponse)
def predict_demand_endpoint(payload: DemandRequest) -> DemandResponse:
    """
    Predict product demand.

    Endpoint:
    POST /predict-demand

    Input:
    {
      "product_id": "P001",
      "date": "2026-05-10",
      "region": "North"
    }
    """
    started = time.perf_counter()

    try:
        predicted = predict_demand(
            product_id=payload.product_id,
            prediction_date=payload.date,
            region=payload.region,
        )
    except Exception as exc:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=400, detail="Invalid prediction request.") from exc

    response_time_ms = round((time.perf_counter() - started) * 1000, 2)
    return DemandResponse(
        product_id=payload.product_id,
        date=payload.date,
        region=payload.region,
        predicted_demand=predicted,
        model_uri=model_metadata["model_uri"],
        rmse=round(model_metadata["rmse"], 4),
        mae=round(model_metadata["mae"], 4),
        response_time_ms=response_time_ms,
    )


# ============================================================
# 11. Test API inside Colab without public hosting
# ============================================================
client = TestClient(app)

valid_response = client.post(
    "/predict-demand",
    json={
        "product_id": "P001",
        "date": "2026-05-10",
        "region": "North",
    },
)

print("Valid API status code:", valid_response.status_code)
print(json.dumps(valid_response.json(), indent=2))

invalid_response = client.post(
    "/predict-demand",
    json={
        "product_id": "BAD_ID",
        "date": "2026-05-10",
        "region": "North",
        "unexpected_field": "blocked",
    },
)

print("Invalid API status code:", invalid_response.status_code)
print(json.dumps(invalid_response.json(), indent=2))


# ============================================================
# 12. Run FastAPI server inside Colab
# ============================================================
def run_api() -> None:
    """Start the API server. In Colab, run this in a background thread."""
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")


nest_asyncio.apply()

# To start the server in Colab, run:
#
# api_thread = threading.Thread(target=run_api, daemon=True)
# api_thread.start()
#
# Then open:
# http://localhost:8000/docs


# ============================================================
# 13. Optional public URL with ngrok
# ============================================================
# Only use ngrok for demos. Do not hard-code your ngrok token in notebooks
# that you share publicly.
#
# from pyngrok import ngrok
# ngrok.set_auth_token("PASTE_YOUR_NGROK_TOKEN_HERE")
# public_url = ngrok.connect(8000)
# print("Public API URL:", public_url)
#
# POST {public_url}/predict-demand
#
# Example request body:
# {
#   "product_id": "P001",
#   "date": "2026-05-10",
#   "region": "North"
# }


# ============================================================
# 14. Azure deployment notes
# ============================================================
azure_documentation = """
Azure implementation guide:

1. Azure Machine Learning Workspace
   - Create an Azure ML workspace.
   - Use the workspace as your MLflow tracking server.
   - Every training run logs RMSE, MAE, parameters, and model artifacts.

2. Data storage
   - Store demand data in Azure Blob Storage, Azure Data Lake, or Azure ML Data Assets.
   - Replace generate_retail_demand() with a loader that reads from your cloud data source.

3. Training job
   - Submit this training workflow as an Azure ML job.
   - Use a compute cluster for repeatable training.
   - Register the trained MLflow model in Azure ML Model Registry.

4. Drift monitoring
   - Save the original training data as the baseline.
   - Compare recent production data against the baseline using detect_drift().
   - If drift_detected is true, trigger retraining.

5. Deployment option A: Azure ML Managed Online Endpoint
   - Best MLOps choice.
   - Deploy the registered model as a managed online endpoint.
   - Azure handles HTTPS endpoint hosting, scaling, monitoring, and model versions.

6. Deployment option B: Azure App Service
   - Simpler for student demos.
   - Deploy the FastAPI app.
   - Use this startup command:
     gunicorn -w 2 -k uvicorn.workers.UvicornWorker -b 0.0.0.0:8000 app:app

7. Security fundamentals
   - Never commit secrets or ngrok tokens.
   - Validate all API inputs.
   - Reject unexpected JSON fields.
   - Use HTTPS in production.
   - Add authentication before exposing a real business API.

8. Monitoring fundamentals
   - Track request count, response time, and failed predictions.
   - Store prediction logs.
   - Periodically run drift detection.
   - Retrain and register a new model version when performance drops or drift appears.
"""

print(azure_documentation)
