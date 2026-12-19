"""Application settings loaded from environment variables."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(__file__).resolve().parent / "data"
SCHEMA_SQL_PATH = Path(__file__).resolve().parent / "db" / "schema.sql"


class Settings(BaseSettings):
    """Central configuration for the D2A FastAPI backend."""

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Database (strictly PostgreSQL / Supabase at runtime)
    database_url: str = Field(default="", alias="DATABASE_URL")
    auto_init_db: bool = Field(default=False, alias="AUTO_INIT_DB")

    # LLM Provider Configuration
    llm_provider: str = Field(default="", alias="LLM_PROVIDER")
    allow_deterministic_dev_mode: bool = Field(
        default=True, alias="ALLOW_DETERMINISTIC_DEV_MODE"
    )

    # Google Gemini
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-2.5-flash", alias="GEMINI_MODEL")

    # OpenAI-Compatible API
    openai_compatible_api_key: str = Field(default="", alias="OPENAI_COMPATIBLE_API_KEY")
    openai_compatible_base_url: str = Field(
        default="https://api.openai.com/v1", alias="OPENAI_COMPATIBLE_BASE_URL"
    )
    openai_compatible_model: str = Field(
        default="gpt-4o-mini", alias="OPENAI_COMPATIBLE_MODEL"
    )

    # Cost Estimation Assumptions (INR)
    usd_to_inr_rate: float = Field(default=84.5, alias="USD_TO_INR_RATE")
    llm_input_price_per_1m_tokens_usd: float = Field(
        default=0.15, alias="LLM_INPUT_PRICE_PER_1M_TOKENS_USD"
    )
    llm_output_price_per_1m_tokens_usd: float = Field(
        default=0.60, alias="LLM_OUTPUT_PRICE_PER_1M_TOKENS_USD"
    )

    # App & Security
    app_env: str = Field(default="development", alias="APP_ENV")
    log_level: str = Field(default="INFO", alias="LOG_LEVEL")
    cors_origins: str = Field(
        default="http://localhost:5173,http://127.0.0.1:5173",
        alias="CORS_ORIGINS",
    )
    tool_execution_timeout_seconds: float = Field(
        default=15.0, alias="TOOL_EXECUTION_TIMEOUT_SECONDS"
    )

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]

    @property
    def normalized_database_url(self) -> str:
        """Normalize postgres:// or postgresql:// URLs to use psycopg 3 driver."""
        url = self.database_url.strip()
        if not url:
            return ""
        if url.startswith("postgres://"):
            return "postgresql+psycopg://" + url[len("postgres://") :]
        if url.startswith("postgresql://"):
            return "postgresql+psycopg://" + url[len("postgresql://") :]
        return url

    def resolve_llm_provider(
        self,
    ) -> tuple[Literal["gemini", "openai_compatible", "deterministic_dev", "unconfigured"], str]:
        """Resolve which LLM mode is active without masking missing keys."""
        requested = self.llm_provider.strip().lower()

        if requested == "gemini":
            if self.gemini_api_key.strip():
                return "gemini", f"Using Google Gemini ({self.gemini_model})."
            return (
                "unconfigured",
                "LLM_PROVIDER is set to 'gemini', but GEMINI_API_KEY is missing.",
            )

        if requested in ("openai_compatible", "openai"):
            if self.openai_compatible_api_key.strip():
                return (
                    "openai_compatible",
                    f"Using OpenAI-compatible provider ({self.openai_compatible_model}).",
                )
            return (
                "unconfigured",
                "LLM_PROVIDER is set to 'openai_compatible', but OPENAI_COMPATIBLE_API_KEY is missing.",
            )

        if requested == "deterministic_dev":
            return (
                "deterministic_dev",
                "Explicitly configured in Deterministic Development Mode (no live LLM calls).",
            )

        # Auto-detect from configured credentials
        if self.gemini_api_key.strip():
            return "gemini", f"Auto-detected Google Gemini ({self.gemini_model})."
        if self.openai_compatible_api_key.strip():
            return (
                "openai_compatible",
                f"Auto-detected OpenAI-compatible provider ({self.openai_compatible_model}).",
            )

        if self.allow_deterministic_dev_mode:
            return (
                "deterministic_dev",
                "No LLM API key configured; running in explicitly labeled Deterministic Development Mode.",
            )

        return (
            "unconfigured",
            "No LLM API key configured. Set GEMINI_API_KEY or OPENAI_COMPATIBLE_API_KEY, "
            "or enable ALLOW_DETERMINISTIC_DEV_MODE=true.",
        )


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
