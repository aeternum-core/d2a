"""SQLAlchemy session management enforcing real PostgreSQL configuration."""

from __future__ import annotations

from collections.abc import Generator
from pathlib import Path
from typing import Any

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.config import SCHEMA_SQL_PATH, get_settings
from app.utils.logging import get_logger, redact_secrets

logger = get_logger(__name__)

_engine: Engine | None = None
_session_factory: sessionmaker[Session] | None = None


class DatabaseConfigurationError(RuntimeError):
    """Raised when DATABASE_URL is missing or invalid."""


def _validate_postgres_url(url: str) -> str:
    if not url:
        raise DatabaseConfigurationError(
            "DATABASE_URL is not configured. Create backend/.env from backend/.env.example "
            "and set DATABASE_URL to your PostgreSQL or Supabase connection string "
            "(e.g. postgresql+psycopg://postgres:postgres@localhost:5432/d2a). "
            "D2A does not silently fall back to an in-memory database."
        )
    if not (url.startswith("postgresql+psycopg://") or url.startswith("postgresql://")):
        raise DatabaseConfigurationError(
            "Unsupported DATABASE_URL scheme. Configure a PostgreSQL or Supabase URL "
            "starting with postgresql:// or postgresql+psycopg://."
        )
    return url


def _safe_error_message(exc: Exception) -> str:
    """Redact credentials/DSN details from database exception strings."""
    msg = redact_secrets(str(exc))
    # Guard against psycopg/sqlalchemy echoing full URI with embedded credentials
    if "://" in msg:
        import re
        msg = re.sub(r"://[^@\s]+@", "://***:***@", msg)
    return msg


def get_engine() -> Engine:
    """Create or return the singleton PostgreSQL SQLAlchemy engine.

    Uses conservative pooling tuned for Supabase Free plan Session Pooler.
    `prepare_threshold=None` ensures compatibility with both Session (5432)
    and Transaction (6543) poolers under psycopg 3.
    """
    global _engine, _session_factory
    if _engine is None:
        settings = get_settings()
        url = _validate_postgres_url(settings.normalized_database_url)
        connect_args: dict[str, Any] = {
            "connect_timeout": 10,
            "prepare_threshold": None,
        }
        # Enforce SSL for Supabase hosted URLs if sslmode is not explicitly specified
        if "supabase." in url and "sslmode=" not in url:
            connect_args["sslmode"] = "require"
        _engine = create_engine(
            url,
            pool_pre_ping=True,
            pool_size=3,
            max_overflow=5,
            pool_timeout=15,
            pool_recycle=1800,
            connect_args=connect_args,
            future=True,
        )
        _session_factory = sessionmaker(bind=_engine, autocommit=False, autoflush=False, expire_on_commit=False)
    return _engine


def get_session_factory() -> sessionmaker[Session]:
    """Return configured sessionmaker bound to the PostgreSQL engine."""
    global _session_factory
    if _session_factory is None:
        get_engine()
    assert _session_factory is not None
    return _session_factory


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a transactional database session."""
    factory = get_session_factory()
    db = factory()
    try:
        yield db
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def check_database_connection() -> dict[str, Any]:
    """Probe PostgreSQL connectivity and report actionable diagnostics."""
    settings = get_settings()
    raw_url = settings.normalized_database_url
    if not raw_url:
        return {
            "connected": False,
            "configured": False,
            "dialect": None,
            "error": (
                "DATABASE_URL is not configured. Copy backend/.env.example to backend/.env "
                "and configure a PostgreSQL or Supabase DATABASE_URL."
            ),
        }
    try:
        engine = get_engine()
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
            table_check = conn.execute(
                text(
                    "SELECT COUNT(*) FROM information_schema.tables "
                    "WHERE table_schema = 'public' AND table_name IN "
                    "('agents', 'agent_versions', 'evaluation_criteria', 'execution_runs', 'execution_traces', 'feedback_events')"
                )
            ).scalar()
        expected = 6
        return {
            "connected": True,
            "configured": True,
            "dialect": "postgresql",
            "schema_initialized": (table_check == expected),
            "tables_found": int(table_check or 0),
            "tables_expected": expected,
            "error": None
            if table_check == expected
            else f"Database connected, but only {table_check}/{expected} required tables found. Run migrations: python -m app.db.migrations.run_migrations",
        }
    except DatabaseConfigurationError as exc:
        return {
            "connected": False,
            "configured": False,
            "dialect": None,
            "error": str(exc),
        }
    except Exception as exc:
        safe_err = _safe_error_message(exc)
        logger.warning("Database connection probe failed: %s", safe_err)
        return {
            "connected": False,
            "configured": True,
            "dialect": "postgresql",
            "schema_initialized": False,
            "error": f"Failed to connect to PostgreSQL: {safe_err}",
        }


def init_schema_from_sql(schema_path: Path | None = None) -> None:
    """Execute schema.sql directly on PostgreSQL when AUTO_INIT_DB=true."""
    target = schema_path or SCHEMA_SQL_PATH
    sql = target.read_text(encoding="utf-8")
    engine = get_engine()
    with engine.begin() as conn:
        conn.exec_driver_sql(sql)
    logger.info("Initialized PostgreSQL schema from %s", target)


def reset_engine_cache() -> None:
    """Dispose and reset cached engine (useful after config updates or tests)."""
    global _engine, _session_factory
    if _engine is not None:
        _engine.dispose()
    _engine = None
    _session_factory = None
