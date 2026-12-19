"""Structured logging configuration that never leaks secret values."""

from __future__ import annotations

import logging
import re
import sys
from typing import Any

_SECRET_PATTERN = re.compile(
    r"(api[_-]?key|password|secret|token|authorization|database_url)\s*[:=]\s*['\"]?([^\s,'\";]+)",
    re.IGNORECASE,
)


def redact_secrets(text: str) -> str:
    """Mask likely secret assignments in log strings."""
    return _SECRET_PATTERN.sub(r"\1=***REDACTED***", text)


class SafeFormatter(logging.Formatter):
    """Formatter emitting clean structured log lines with secret redaction."""

    def format(self, record: logging.LogRecord) -> str:
        base = super().format(record)
        return redact_secrets(base)


def configure_logging(level: str = "INFO") -> None:
    """Configure root logger for the D2A backend."""
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        SafeFormatter(
            fmt="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
            datefmt="%Y-%m-%dT%H:%M:%S",
        )
    )
    root = logging.getLogger()
    root.setLevel(numeric_level)
    root.handlers.clear()
    root.addHandler(handler)
    # Quiet noisy third-party loggers
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("urllib3").setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    """Return a module logger."""
    return logging.getLogger(name)


def log_event(logger: logging.Logger, level: int, event: str, **fields: Any) -> None:
    """Log a structured key=value event safely."""
    safe_parts = []
    for k, v in fields.items():
        if any(s in k.lower() for s in ("key", "password", "secret", "token")):
            safe_parts.append(f"{k}=***REDACTED***")
        else:
            safe_parts.append(f"{k}={v!r}")
    suffix = " " + " ".join(safe_parts) if safe_parts else ""
    logger.log(level, "event=%s%s", event, suffix)
