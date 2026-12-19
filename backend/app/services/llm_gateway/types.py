"""Core gateway types, capability contracts, error classifications, and attempt records."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Callable, Literal


class CancellationToken:
    """Thread-safe cancellation token that closes registered in-flight HTTP clients."""

    def __init__(self) -> None:
        self._event = threading.Event()
        self._lock = threading.Lock()
        self._closers: list[Callable[[], Any]] = []

    @property
    def is_cancelled(self) -> bool:
        return self._event.is_set()

    def register_closer(self, closer: Callable[[], Any]) -> None:
        invoke_now = False
        with self._lock:
            if self._event.is_set():
                invoke_now = True
            else:
                self._closers.append(closer)
        if invoke_now:
            try:
                closer()
            except Exception:
                pass

    def unregister_closer(self, closer: Callable[[], Any]) -> None:
        with self._lock:
            if closer in self._closers:
                self._closers.remove(closer)

    def cancel(self) -> None:
        with self._lock:
            self._event.set()
            closers = list(self._closers)
            self._closers.clear()
        for closer in closers:
            try:
                closer()
            except Exception:
                pass


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class TaskProfile(str, Enum):
    """Task-specific latency, deadline, and reasoning profiles."""

    STRUCTURED_FAST = "structured_fast"
    REASONING_MEDIUM = "reasoning_medium"
    REASONING_HEAVY = "reasoning_heavy"


class ErrorClass(str, Enum):
    """Strict 7-way error classification driving retry, cooldown, and circuit behavior."""

    AUTH_CONFIG = "auth_config"                # 401/403 or missing creds -> provider unhealthy, NO retry
    MODEL_UNAVAILABLE = "model_unavailable"    # 404 -> only this model unavailable, NO retry
    RATE_LIMIT = "rate_limit"                  # 429 -> cooldown only this model (respect Retry-After)
    TRANSIENT_SERVER = "transient_server"      # 500/502/503/504 -> retry/circuit on this model only
    NETWORK_TIMEOUT = "network_timeout"        # timeout/connection -> retry/circuit on this model only
    VALIDATION_ERROR = "validation_error"      # invalid JSON / Pydantic / truncation -> fallback allowed, NO circuit trip
    BUSINESS_ERROR = "business_error"          # caller/domain error -> NO retry, NO circuit trip


class CircuitState(str, Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


CostSource = Literal["estimate", "provider_reported", "unavailable", "deterministic_no_llm"]


@dataclass(frozen=True)
class ModelCapabilities:
    """Explicitly declared capabilities for a model — never assumed from endpoint alone."""

    supports_json_schema: bool = False
    supports_json_mode: bool = True
    supports_tools: bool = False
    max_context_tokens: int = 32768
    reasoning_tier: Literal["fast", "medium", "heavy"] = "medium"
    is_free_tier: bool = False
    is_thinking_model: bool = False
    supports_custom_sampling: bool = True  # Gemini 4 thinking models disallow custom temp/top_p/top_k


@dataclass(frozen=True)
class ProviderConfig:
    """Configuration for a single LLM provider."""

    provider_id: str
    display_name: str
    enabled: bool
    is_paid: bool = False
    api_key: str = ""
    base_url: str | None = None
    rpm_limit: int = 30
    max_concurrency: int = 2
    timeout_override_s: float | None = None
    extra_headers: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for a specific model under a provider."""

    provider_id: str
    model_id: str
    capabilities: ModelCapabilities
    priority: int = 100
    input_cost_per_1m_usd: float | None = None
    output_cost_per_1m_usd: float | None = None
    max_output_tokens: int | None = None
    rpm_limit: int | None = None
    max_concurrency: int | None = None
    allowed_profiles: tuple[TaskProfile, ...] = (
        TaskProfile.STRUCTURED_FAST,
        TaskProfile.REASONING_MEDIUM,
        TaskProfile.REASONING_HEAVY,
    )

    @property
    def key(self) -> str:
        return f"{self.provider_id}:{self.model_id}"


@dataclass(frozen=True)
class GatewayRequest:
    """Normalized request passed from ModelRouter to any provider adapter."""

    system_prompt: str
    user_prompt: str
    response_model: type[Any]
    task_profile: TaskProfile = TaskProfile.REASONING_MEDIUM
    require_json_schema: bool = False
    require_json_mode: bool = True
    require_tools: bool = False
    min_context_tokens: int = 0
    timeout_s: float = 30.0
    temperature: float | None = 0.1
    max_output_tokens: int | None = None
    task_type: str = "general"
    cancel_token: CancellationToken | None = None


@dataclass
class AttemptRecord:
    """Single recorded attempt inside a request's attempt chain (secrets redacted)."""

    provider: str
    model_id: str
    attempt_number: int
    kind: Literal["primary", "retry", "fallback"]
    status: Literal["success", "error", "skipped"]
    error_class: str | None = None
    status_code: int | None = None
    latency_ms: float = 0.0
    retry_after_s: float | None = None
    message: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model_id": self.model_id,
            "attempt_number": self.attempt_number,
            "kind": self.kind,
            "status": self.status,
            "error_class": self.error_class,
            "status_code": self.status_code,
            "latency_ms": round(self.latency_ms, 3),
            "retry_after_s": self.retry_after_s,
            "message": self.message,
        }


@dataclass
class AdapterResponse:
    """Normalized raw response returned by a single provider adapter call."""

    raw_text: str
    provider: str
    model_id: str
    finish_reason: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    thinking_tokens: int | None = None
    total_tokens: int | None = None
    usage_available: bool = False
    provider_reported_cost_usd: float | None = None
    latency_ms: float = 0.0


class AdapterError(Exception):
    """Structured error raised by provider adapters with explicit classification."""

    def __init__(
        self,
        message: str,
        *,
        error_class: ErrorClass,
        status_code: int | None = None,
        retry_after_s: float | None = None,
        provider: str = "",
        model_id: str = "",
    ) -> None:
        super().__init__(message)
        self.error_class = error_class
        self.status_code = status_code
        self.retry_after_s = retry_after_s
        self.provider = provider
        self.model_id = model_id


class GatewayRoutingError(RuntimeError):
    """Raised when no candidate succeeds within policy/deadline/budget (no silent fallback)."""

    def __init__(
        self,
        message: str,
        *,
        attempt_chain: list[AttemptRecord] | None = None,
        error_class: ErrorClass | None = None,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.attempt_chain = attempt_chain or []
        self.error_class = error_class
        self.status_code = status_code

    def summary_dict(self) -> dict[str, Any]:
        return {
            "error": str(self),
            "error_class": self.error_class.value if self.error_class else None,
            "attempt_chain": [a.to_dict() for a in self.attempt_chain],
        }


@dataclass
class GatewayResult:
    """Normalized successful result returned by ModelRouter."""

    data: Any
    provider: str
    execution_mode: str
    model_requested: str | None
    model_id: str | None
    task_profile: str
    task_type: str
    routing_reason: str
    failover_triggered: bool
    attempt_chain: list[AttemptRecord]
    retry_count: int
    finish_reason: str | None
    input_tokens: int | None
    output_tokens: int | None
    thinking_tokens: int | None
    total_tokens: int | None
    usage_available: bool
    latency_ms: float
    estimated_cost_inr: float | None
    cost_available: bool
    cost_source: CostSource
    provider_health: dict[str, Any] = field(default_factory=dict)
    model_health: dict[str, Any] = field(default_factory=dict)
    timestamp: str = field(default_factory=utcnow_iso)
    provider_notice: str = ""

    def to_provenance(self) -> dict[str, Any]:
        """Serialize into existing JSONB-compatible llm_provenance schema."""
        return {
            "provider": self.provider,
            "mode": self.execution_mode,
            "model_requested": self.model_requested,
            "model_id": self.model_id,
            "task_profile": self.task_profile,
            "task_type": self.task_type,
            "routing_reason": self.routing_reason,
            "failover_triggered": self.failover_triggered,
            "retry_count": self.retry_count,
            "attempt_chain": [a.to_dict() for a in self.attempt_chain],
            "finish_reason": self.finish_reason,
            "timestamp": self.timestamp,
            "usage_available": self.usage_available,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "thinking_tokens": self.thinking_tokens,
            "total_tokens": self.total_tokens,
            "estimated_cost_inr": self.estimated_cost_inr,
            "cost_available": self.cost_available,
            "cost_source": self.cost_source,
            "cost_is_estimate": self.cost_source == "estimate",
            "latency_ms": round(self.latency_ms, 3),
            "call_count": 1 if self.provider != "deterministic_dev" else 0,
            "attempts_total": len([a for a in self.attempt_chain if a.status != "skipped"]),
        }
