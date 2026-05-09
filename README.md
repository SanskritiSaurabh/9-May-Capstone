# Smart Retail Demand Forecasting System

Mini MLOps project for retail demand forecasting:

- Data ingestion from CSV or generated sample data
- Preprocessing with date, product, and region features
- Regression model training and evaluation
- MLflow experiment tracking and model versioning
- Data drift detection
- FastAPI prediction endpoint: `POST /predict-demand`

## Run locally

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python scripts/generate_sample_data.py
python src/train.py --data data/retail_demand.csv
python src/drift.py --baseline data/retail_demand.csv --current data/retail_demand.csv
uvicorn src.api:app --reload
```

## API request

```bash
curl -X POST http://127.0.0.1:8000/predict-demand \
  -H "Content-Type: application/json" \
  -d "{\"product_id\":\"P001\",\"date\":\"2026-05-10\",\"region\":\"North\"}"
```

## API response

```json
{
  "product_id": "P001",
  "date": "2026-05-10",
  "region": "North",
  "predicted_demand": 123.45,
  "model_uri": "runs:/..."
}
```
