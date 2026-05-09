import argparse
import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.features import add_date_features


TARGET = "demand"
MODEL_NAME = "smart-retail-demand-forecaster"


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if TARGET not in df.columns:
        raise ValueError(f"Training data must include '{TARGET}' column")
    return df


def build_pipeline() -> Pipeline:
    categorical = ["product_id", "region"]
    numeric = ["day_of_week", "month", "quarter", "is_weekend", "day_of_year"]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
            ("num", "passthrough", numeric),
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


def train(data_path: str) -> dict:
    raw_df = load_data(data_path)
    df = add_date_features(raw_df)
    X = df.drop(columns=[TARGET])
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    mlflow.set_experiment("smart-retail-demand-forecasting")
    with mlflow.start_run() as run:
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

        Path("models").mkdir(exist_ok=True)
        local_model_path = Path("models/latest_model.joblib")
        joblib.dump(pipeline, local_model_path)

        model_uri = f"runs:/{run.info.run_id}/model"
        metadata = {
            "run_id": run.info.run_id,
            "model_uri": model_uri,
            "local_model_path": str(local_model_path),
            "rmse": rmse,
            "mae": mae,
        }
        Path("models/latest_model.json").write_text(json.dumps(metadata, indent=2))

    return metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/retail_demand.csv")
    args = parser.parse_args()
    metadata = train(args.data)
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
