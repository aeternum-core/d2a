"""Isolated test database fixtures.

If TEST_DATABASE_URL is set (PostgreSQL), integration tests run against PostgreSQL.
Otherwise, pytest runs against a temporary SQLite file on disk solely for isolated
automated testing (runtime app NEVER substitutes SQLite or in-memory storage).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config import get_settings
from app.db.session import get_db
from app.main import app
from app.models.database_models import Base


@pytest.fixture(autouse=True)
def _isolate_offline_llm(monkeypatch):
    """Keep the regular pytest suite 100% offline regardless of backend/.env."""
    monkeypatch.setenv("LLM_PROVIDER", "deterministic_dev")
    monkeypatch.setenv("GEMINI_API_KEY", "")
    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", "")
    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture(scope="function")
def test_db_session(tmp_path: Path):
    test_pg = os.environ.get("TEST_DATABASE_URL", "").strip()
    if test_pg:
        engine = create_engine(test_pg, future=True)
    else:
        db_file = tmp_path / "d2a_test.sqlite"
        engine = create_engine(
            f"sqlite:///{db_file}",
            connect_args={"check_same_thread": False},
            future=True,
        )

        @event.listens_for(engine, "connect")
        def _set_sqlite_pragma(dbapi_connection, _connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

    Base.metadata.create_all(bind=engine)
    TestingSessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False, expire_on_commit=False)
    session = TestingSessionLocal()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


@pytest.fixture(scope="function")
def api_client(test_db_session):
    def override_get_db():
        try:
            yield test_db_session
        except Exception:
            test_db_session.rollback()
            raise

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as client:
        yield client
    app.dependency_overrides.clear()
