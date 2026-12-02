"""Structured (JSON) logging with a request ID on every line.

Only metadata is logged (method, path, status, duration). Image bytes, file
names and prediction results are never logged.
"""

from __future__ import annotations

import json
import logging
from contextvars import ContextVar
from datetime import datetime, timezone

request_id_var: ContextVar[str] = ContextVar("request_id", default="-")

LOGGER_NAME = "dr_api"


class JsonFormatter(logging.Formatter):
    """One JSON object per log line."""

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "time": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "request_id": request_id_var.get(),
        }
        entry.update(getattr(record, "extra_fields", {}))
        if record.exc_info:
            entry["exception"] = record.exc_info[0].__name__  # type only, no message or traceback text
        return json.dumps(entry, ensure_ascii=False)


class TextFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        extra = " ".join(f"{k}={v}" for k, v in getattr(record, "extra_fields", {}).items())
        return f"{self.formatTime(record)} {record.levelname} [{request_id_var.get()}] {record.getMessage()} {extra}".rstrip()


def configure_logging(level: str = "INFO", json_logs: bool = True) -> logging.Logger:
    """Configure the application logger (``dr_api``). Safe to call more than once."""
    logger = logging.getLogger(LOGGER_NAME)
    logger.handlers.clear()
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter() if json_logs else TextFormatter())
    logger.addHandler(handler)
    logger.setLevel(level.upper())
    logger.propagate = False
    return logger


def log(logger: logging.Logger, message: str, level: int = logging.INFO, **fields: object) -> None:
    """Log ``message`` with extra structured fields."""
    logger.log(level, message, extra={"extra_fields": fields})
