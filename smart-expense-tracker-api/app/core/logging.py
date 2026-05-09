import logging
from datetime import datetime, timezone
from time import perf_counter

from fastapi import Request
from pymongo import MongoClient
from pymongo.errors import PyMongoError, ServerSelectionTimeoutError
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import Response

from app.core.config import Settings

logger = logging.getLogger(__name__)


class MongoRequestLogger:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.collection = None
        if not settings.mongodb_uri:
            return

        try:
            client = MongoClient(settings.mongodb_uri, serverSelectionTimeoutMS=1500)
            client.admin.command("ping")
            database = client[settings.mongodb_database]
            self.collection = database[settings.mongodb_collection]
        except (PyMongoError, ServerSelectionTimeoutError) as exc:
            logger.warning("MongoDB logging disabled: %s", exc)

    def write(self, document: dict) -> None:
        if self.collection is None:
            logger.info("api_log=%s", document)
            return

        try:
            self.collection.insert_one(document)
        except PyMongoError as exc:
            logger.warning("Could not write API log to MongoDB: %s", exc)


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    def __init__(self, app, request_logger: MongoRequestLogger) -> None:
        super().__init__(app)
        self.request_logger = request_logger

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        start = perf_counter()
        response = await call_next(request)
        duration_ms = round((perf_counter() - start) * 1000, 2)

        self.request_logger.write(
            {
                "timestamp": datetime.now(timezone.utc),
                "method": request.method,
                "path": request.url.path,
                "query": str(request.url.query),
                "status_code": response.status_code,
                "duration_ms": duration_ms,
                "client_host": request.client.host if request.client else None,
            }
        )
        return response
