"""Standalone PostgreSQL migration runner using psycopg 3."""

from __future__ import annotations

import sys
from pathlib import Path

import psycopg

# Ensure backend package root is importable
BACKEND_ROOT = Path(__file__).resolve().parents[3]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from app.config import get_settings  # noqa: E402

MIGRATIONS_DIR = Path(__file__).resolve().parent


def run_migrations(database_url: str | None = None) -> list[str]:
    """Apply pending SQL migrations in filename order."""
    settings = get_settings()
    raw_url = (database_url or settings.database_url).strip()
    if not raw_url:
        raise RuntimeError(
            "DATABASE_URL is not configured. Set DATABASE_URL in backend/.env "
            "to your PostgreSQL or Supabase connection string before running migrations."
        )

    # psycopg.connect expects postgresql:// rather than postgresql+psycopg://
    pg_url = raw_url.replace("postgresql+psycopg://", "postgresql://")
    if pg_url.startswith("postgres://"):
        pg_url = "postgresql://" + pg_url[len("postgres://") :]

    applied: list[str] = []
    sql_files = sorted(MIGRATIONS_DIR.glob("*.sql"))

    connect_kwargs: dict[str, object] = {"autocommit": False, "connect_timeout": 15}
    if "supabase." in pg_url and "sslmode=" not in pg_url:
        connect_kwargs["sslmode"] = "require"

    with psycopg.connect(pg_url, **connect_kwargs) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS schema_migrations (
                    version    TEXT PRIMARY KEY,
                    applied_at TIMESTAMPTZ NOT NULL DEFAULT now()
                )
                """
            )
            cur.execute("SELECT version FROM schema_migrations")
            done = {row[0] for row in cur.fetchall()}

            for path in sql_files:
                version = path.name
                if version in done:
                    continue
                sql = path.read_text(encoding="utf-8")
                cur.execute(sql)
                cur.execute(
                    "INSERT INTO schema_migrations (version) VALUES (%s)",
                    (version,),
                )
                applied.append(version)
        conn.commit()

    return applied


if __name__ == "__main__":
    result = run_migrations()
    if result:
        print(f"Applied migrations: {', '.join(result)}")
    else:
        print("Database schema is already up to date.")
