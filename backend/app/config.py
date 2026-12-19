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

    # Google Gemini (google-genai SDK)
    gemini_api_key: str = Field(default="", alias="GEMINI_API_KEY")
    gemini_model: str = Field(default="gemini-3.5-flash-lite", alias="GEMINI_MODEL")

    # Bounded LLM Timeout, Retries & Token Limits
    llm_timeout_seconds: float = Field(default=45.0, alias="LLM_TIMEOUT_SECONDS", ge=5.0, le=180.0)
    llm_max_retries: int = Field(default=2, alias="LLM_MAX_RETRIES", ge=0, le=2)
    llm_max_output_tokens: int = Field(default=4096, alias="LLM_MAX_OUTPUT_TOKENS", ge=512, le=16384)

    # Gateway Task-Profile Timeouts & Overall Workflow Deadline (seconds)
    llm_timeout_structured_fast_s: float = Field(default=15.0, alias="LLM_TIMEOUT_STRUCTURED_FAST_S", ge=5.0, le=120.0)
    llm_timeout_reasoning_medium_s: float = Field(default=30.0, alias="LLM_TIMEOUT_REASONING_MEDIUM_S", ge=5.0, le=180.0)
    llm_timeout_reasoning_heavy_s: float = Field(default=60.0, alias="LLM_TIMEOUT_REASONING_HEAVY_S", ge=10.0, le=300.0)
    llm_workflow_deadline_s: float = Field(default=90.0, alias="LLM_WORKFLOW_DEADLINE_S", ge=15.0, le=300.0)
    llm_total_attempt_budget: int = Field(default=3, alias="LLM_TOTAL_ATTEMPT_BUDGET", ge=1, le=6)
    llm_circuit_failure_threshold: int = Field(default=2, alias="LLM_CIRCUIT_FAILURE_THRESHOLD", ge=1, le=10)
    llm_circuit_cooldown_s: float = Field(default=60.0, alias="LLM_CIRCUIT_COOLDOWN_S", ge=5.0, le=600.0)

    # Cost Safety & Free-Only Routing Policies (explicit opt-in required for paid fallback)
    llm_free_only_mode: bool = Field(default=True, alias="LLM_FREE_ONLY_MODE")
    llm_allow_paid_fallback: bool = Field(default=False, alias="LLM_ALLOW_PAID_FALLBACK")
    llm_allow_cross_provider_fallback: bool = Field(default=False, alias="LLM_ALLOW_CROSS_PROVIDER_FALLBACK")
    llm_budget_inr_limit: float | None = Field(default=None, alias="LLM_BUDGET_INR_LIMIT")
    gemini_fallback_model: str = Field(default="", alias="GEMINI_FALLBACK_MODEL")

    # OpenRouter (Optional OpenAI-compatible gateway)
    openrouter_api_key: str = Field(default="", alias="OPENROUTER_API_KEY")
    openrouter_base_url: str = Field(default="https://openrouter.ai/api/v1", alias="OPENROUTER_BASE_URL")
    openrouter_model: str = Field(default="", alias="OPENROUTER_MODEL")
    openrouter_model_is_free: bool = Field(default=True, alias="OPENROUTER_MODEL_IS_FREE")
    openrouter_supports_json_schema: bool = Field(default=False, alias="OPENROUTER_SUPPORTS_JSON_SCHEMA")

    # Ollama (Optional local endpoint)
    ollama_enabled: bool = Field(default=False, alias="OLLAMA_ENABLED")
    ollama_base_url: str = Field(default="http://127.0.0.1:11434/v1", alias="OLLAMA_BASE_URL")
    ollama_model: str = Field(default="", alias="OLLAMA_MODEL")

    # OpenAI BYOK (Optional paid provider — requires explicit opt-in)
    openai_byok_enabled: bool = Field(default=False, alias="OPENAI_BYOK_ENABLED")
    openai_compatible_api_key: str = Field(default="", alias="OPENAI_COMPATIBLE_API_KEY")
    openai_compatible_base_url: str = Field(
        default="https://api.openai.com/v1", alias="OPENAI_COMPATIBLE_BASE_URL"
    )
    openai_compatible_model: str = Field(
        default="gpt-4o-mini", alias="OPENAI_COMPATIBLE_MODEL"
    )

    # Optional Gemini Cost Estimation Rates (None = unavailable; never invent ₹0.00)
    gemini_input_cost_per_1m_usd: float | None = Field(
        default=None, alias="GEMINI_INPUT_COST_PER_1M_USD"
    )
    gemini_output_cost_per_1m_usd: float | None = Field(
        default=None, alias="GEMINI_OUTPUT_COST_PER_1M_USD"
    )
    usd_to_inr: float | None = Field(default=None, alias="USD_TO_INR")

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

    @property
    def pricing_configured(self) -> bool:
        """True only when all required INR cost-estimation rates are explicitly set."""
        return (
            self.gemini_input_cost_per_1m_usd is not None
            and self.gemini_output_cost_per_1m_usd is not None
            and self.usd_to_inr is not None
            and self.gemini_input_cost_per_1m_usd >= 0
            and self.gemini_output_cost_per_1m_usd >= 0
            and self.usd_to_inr > 0
        )

    def resolve_llm_provider(
        self,
    ) -> tuple[Literal["gemini", "openai_compatible", "deterministic_dev", "unconfigured"], str]:
        """Resolve which LLM mode is active without masking missing credentials."""
        requested = self.llm_provider.strip().lower()

        if requested == "gemini":
            if self.gemini_api_key.strip():
                return "gemini", f"Live Google Gemini configured ({self.gemini_model})."
            return (
                "unconfigured",
                "LLM_PROVIDER is set to 'gemini', but GEMINI_API_KEY is missing in backend/.env.",
            )

        if requested in ("openai_compatible", "openai"):
            if self.openai_compatible_api_key.strip():
                return (
                    "openai_compatible",
                    f"Live OpenAI-compatible provider configured ({self.openai_compatible_model}).",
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

        if requested:
            return (
                "unconfigured",
                f"Unsupported LLM_PROVIDER='{requested}'. Use 'gemini', 'openai_compatible', or 'deterministic_dev'.",
            )

        # Auto-detect only when LLM_PROVIDER is unset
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
            "or set LLM_PROVIDER=deterministic_dev.",
        )


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
