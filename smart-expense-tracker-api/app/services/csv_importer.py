import csv
import io
from decimal import Decimal, InvalidOperation

from fastapi import UploadFile
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.schemas.expense import ExpenseCreate
from app.services.expense_service import create_expense

REQUIRED_COLUMNS = {"title", "amount", "category", "expense_date"}


async def import_expenses_from_csv(db: Session, file: UploadFile) -> dict:
    raw = await file.read()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        return {"created": 0, "errors": [{"row": 0, "message": "CSV must be UTF-8 encoded"}]}

    reader = csv.DictReader(io.StringIO(text))
    if not reader.fieldnames:
        return {"created": 0, "errors": [{"row": 0, "message": "CSV file is empty"}]}

    missing = REQUIRED_COLUMNS.difference(reader.fieldnames)
    if missing:
        return {
            "created": 0,
            "errors": [{"row": 0, "message": f"Missing columns: {', '.join(sorted(missing))}"}],
        }

    created = 0
    errors: list[dict] = []
    for row_number, row in enumerate(reader, start=2):
        try:
            row["amount"] = Decimal(row["amount"])
            payload = ExpenseCreate.model_validate(row)
            create_expense(db, payload)
            created += 1
        except (InvalidOperation, ValidationError, ValueError) as exc:
            errors.append({"row": row_number, "message": str(exc)})

    return {"created": created, "errors": errors}
