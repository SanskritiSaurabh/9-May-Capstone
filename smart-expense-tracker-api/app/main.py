import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.core.config import get_settings
from app.core.logging import MongoRequestLogger, RequestLoggingMiddleware
from app.db.base import Base
from app.db.session import engine

logging.basicConfig(level=logging.INFO)


def create_app() -> FastAPI:
    settings = get_settings()
    Base.metadata.create_all(bind=engine)

    app = FastAPI(
        title=settings.app_name,
        version="1.0.0",
        description="CRUD, CSV upload, MongoDB logging, tests, Docker, and CI/CD for expense tracking.",
        debug=settings.debug,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(RequestLoggingMiddleware, request_logger=MongoRequestLogger(settings))
    app.include_router(router)
    return app


app = create_app()
