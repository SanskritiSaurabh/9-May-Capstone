# Smart Expense Tracker API

A lightweight Python backend project built with FastAPI. It supports expense CRUD, CSV upload, API logging in MongoDB, Postman testing, unit tests, Docker, and GitHub Actions CI.

## Tech Stack

- Python 3.12
- FastAPI
- SQLAlchemy
- SQLite for expense storage
- MongoDB for API request logs
- Pytest
- Docker and Docker Compose
- GitHub Actions

## Project Structure

```text
smart-expense-tracker-api/
  app/
    api/routes.py              # API endpoints
    core/config.py             # Environment settings
    core/logging.py            # MongoDB request logging middleware
    db/session.py              # SQLAlchemy database session
    models/expense.py          # Expense database model
    schemas/expense.py         # Request/response validation
    services/                  # Business logic
    main.py                    # FastAPI application
  tests/                       # Unit tests
  postman/                     # Postman collection
  .github/workflows/ci.yml     # CI pipeline
  Dockerfile
  docker-compose.yml
  sample_expenses.csv
```

## 1. Local Setup

Create and activate a virtual environment:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Create your environment file:

```bash
copy .env.example .env
```

Start the API:

```bash
uvicorn app.main:app --reload
```

Open:

- Swagger UI: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/api/v1/health

## 2. Run with Docker

This starts the API and MongoDB together:

```bash
docker compose up --build
```

API URL:

```text
http://127.0.0.1:8000
```

## 3. API Endpoints

### Health Check

```http
GET /api/v1/health
```

### Add Expense

```http
POST /api/v1/expenses
Content-Type: application/json
```

```json
{
  "title": "Lunch",
  "amount": "250.00",
  "category": "Food",
  "expense_date": "2026-05-09",
  "note": "Team lunch"
}
```

### View Expenses

```http
GET /api/v1/expenses
GET /api/v1/expenses?category=Food
GET /api/v1/expenses?skip=0&limit=10
```

### View One Expense

```http
GET /api/v1/expenses/1
```

### Update Expense

```http
PATCH /api/v1/expenses/1
Content-Type: application/json
```

```json
{
  "amount": "300.00",
  "note": "Updated amount"
}
```

### Delete Expense

```http
DELETE /api/v1/expenses/1
```

### Upload CSV

```http
POST /api/v1/expenses/upload-csv
Content-Type: multipart/form-data
```

Upload a CSV file with these columns:

```csv
title,amount,category,expense_date,note
Breakfast,180.00,Food,2026-05-09,Idli and coffee
```

A sample file is included at `sample_expenses.csv`.

## 4. MongoDB Logs

Every request is logged through middleware. If MongoDB is running, logs are stored in:

```text
Database: smart_expense_tracker
Collection: api_logs
```

If MongoDB is not available, the API still works and writes log documents to the normal application logger.

## 5. Postman Testing

Import this file in Postman:

```text
postman/Smart_Expense_Tracker_API.postman_collection.json
```

Set the collection variable:

```text
base_url = http://127.0.0.1:8000
```

## 6. Run Unit Tests

```bash
pytest -q
```

Run linting:

```bash
ruff check .
```

## 7. Push to GitHub

```bash
git init
git add .
git commit -m "Build Smart Expense Tracker API"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/smart-expense-tracker-api.git
git push -u origin main
```

GitHub Actions will run automatically on push and pull requests to `main`.

## Next Episode Guide

Use this flow to explain the project in a tutorial:

1. Introduce the project goal: a backend expense tracker with real production-style pieces.
2. Show the folder structure and explain routes, schemas, models, services, and config.
3. Build the expense model and Pydantic schemas.
4. Implement CRUD APIs with FastAPI and SQLAlchemy.
5. Add CSV upload using `UploadFile` and `csv.DictReader`.
6. Add MongoDB logging middleware and explain why logs are separate from business data.
7. Test all APIs in Swagger and Postman.
8. Write unit tests for CRUD and CSV upload.
9. Dockerize the API with MongoDB using Compose.
10. Push the project to GitHub and show the CI pipeline running tests.

Suggested improvements for a later episode:

- User authentication with JWT
- Monthly expense summary endpoint
- Category-wise analytics
- PostgreSQL instead of SQLite
- Alembic migrations
- Deployment on Render, Railway, or AWS
