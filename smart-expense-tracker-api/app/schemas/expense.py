from datetime import date, datetime
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field


class ExpenseBase(BaseModel):
    title: str = Field(..., min_length=1, max_length=120, examples=["Lunch"])
    amount: Decimal = Field(..., gt=0, decimal_places=2, examples=["250.00"])
    category: str = Field(..., min_length=1, max_length=80, examples=["Food"])
    expense_date: date = Field(..., examples=["2026-05-09"])
    note: str | None = Field(default=None, max_length=255, examples=["Team lunch"])


class ExpenseCreate(ExpenseBase):
    pass


class ExpenseUpdate(BaseModel):
    title: str | None = Field(default=None, min_length=1, max_length=120)
    amount: Decimal | None = Field(default=None, gt=0, decimal_places=2)
    category: str | None = Field(default=None, min_length=1, max_length=80)
    expense_date: date | None = None
    note: str | None = Field(default=None, max_length=255)


class ExpenseRead(ExpenseBase):
    id: int
    created_at: datetime
    updated_at: datetime

    model_config = ConfigDict(from_attributes=True)
