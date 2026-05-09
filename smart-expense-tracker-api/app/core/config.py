from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "Smart Expense Tracker API"
    app_env: str = "development"
    debug: bool = True
    database_url: str = "sqlite:///./expenses.db"
    mongodb_uri: str | None = "mongodb://localhost:27017"
    mongodb_database: str = "smart_expense_tracker"
    mongodb_collection: str = "api_logs"
    cors_origins: list[str] = Field(default_factory=lambda: ["*"])

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


@lru_cache
def get_settings() -> Settings:
    return Settings()
