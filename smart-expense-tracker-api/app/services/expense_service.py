from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.expense import Expense
from app.schemas.expense import ExpenseCreate, ExpenseUpdate


def create_expense(db: Session, payload: ExpenseCreate) -> Expense:
    expense = Expense(**payload.model_dump())
    db.add(expense)
    db.commit()
    db.refresh(expense)
    return expense


def get_expense(db: Session, expense_id: int) -> Expense | None:
    return db.get(Expense, expense_id)


def list_expenses(
    db: Session,
    skip: int = 0,
    limit: int = 100,
    category: str | None = None,
) -> list[Expense]:
    query = select(Expense).order_by(Expense.expense_date.desc(), Expense.id.desc())
    if category:
        query = query.where(Expense.category.ilike(f"%{category}%"))
    return list(db.scalars(query.offset(skip).limit(limit)))


def update_expense(db: Session, expense_id: int, payload: ExpenseUpdate) -> Expense | None:
    expense = get_expense(db, expense_id)
    if expense is None:
        return None

    for key, value in payload.model_dump(exclude_unset=True).items():
        setattr(expense, key, value)

    db.commit()
    db.refresh(expense)
    return expense


def delete_expense(db: Session, expense_id: int) -> bool:
    expense = get_expense(db, expense_id)
    if expense is None:
        return False

    db.delete(expense)
    db.commit()
    return True
