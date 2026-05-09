from io import BytesIO


def test_health_check(client):
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_create_list_update_delete_expense(client):
    payload = {
        "title": "Coffee",
        "amount": "120.50",
        "category": "Food",
        "expense_date": "2026-05-09",
        "note": "Morning coffee",
    }

    create_response = client.post("/api/v1/expenses", json=payload)
    assert create_response.status_code == 201
    expense = create_response.json()
    assert expense["title"] == "Coffee"

    list_response = client.get("/api/v1/expenses")
    assert list_response.status_code == 200
    assert len(list_response.json()) == 1

    update_response = client.patch(
        f"/api/v1/expenses/{expense['id']}",
        json={"amount": "150.00", "category": "Snacks"},
    )
    assert update_response.status_code == 200
    assert update_response.json()["category"] == "Snacks"

    delete_response = client.delete(f"/api/v1/expenses/{expense['id']}")
    assert delete_response.status_code == 204

    missing_response = client.get(f"/api/v1/expenses/{expense['id']}")
    assert missing_response.status_code == 404


def test_upload_csv(client):
    csv_data = (
        "title,amount,category,expense_date,note\n"
        "Taxi,350.00,Travel,2026-05-09,Airport ride\n"
        "Book,499.00,Education,2026-05-08,Backend learning\n"
    )

    response = client.post(
        "/api/v1/expenses/upload-csv",
        files={"file": ("expenses.csv", BytesIO(csv_data.encode("utf-8")), "text/csv")},
    )

    assert response.status_code == 200
    assert response.json()["created"] == 2
    assert response.json()["errors"] == []
