"""Backward-compatible LLMService facade over the D2A Intelligent Multi-Provider LLM Gateway.

Preserves all existing caller signatures (`LLMService`, `TokenUsage`, `LLMProvenance`,
`merge_provenance`, `compute_estimated_cost_inr`, `LLMConfigurationError`, `LLMInvocationError`)
while routing every live request through the centralized `ModelRouter`.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, TypeVar

from pydantic import BaseModel

from app.config import Settings, get_settings
from app.services.llm_gateway.adapters.base import extract_json_object
from app.services.llm_gateway.adapters.deterministic_adapter import DeterministicAdapter
from app.services.llm_gateway.adapters.gemini_adapter import GeminiAdapter
from app.services.llm_gateway.adapters.openai_compat_adapter import OpenAICompatibleAdapter
from app.services.llm_gateway.health import GatewayHealthTracker
from app.services.llm_gateway.rate_limiter import RateLimiterRegistry
from app.services.llm_gateway.router import ModelRouter
from app.services.llm_gateway.types import (
    ErrorClass,
    GatewayRequest,
    GatewayRoutingError,
    TaskProfile,
)

T = TypeVar("T", bound=BaseModel)

# Process-local shared gateway tracker/limiter so /health reflects real runtime traffic
_shared_lock = threading.Lock()
_shared_health: GatewayHealthTracker | None = None
_shared_rate_limiter: RateLimiterRegistry | None = None


def get_shared_health(settings: Settings | None = None) -> GatewayHealthTracker:
    global _shared_health
    with _shared_lock:
        if _shared_health is None:
            cfg = settings or get_settings()
            _shared_health = GatewayHealthTracker(
                failure_threshold=cfg.llm_circuit_failure_threshold,
                cooldown_seconds=cfg.llm_circuit_cooldown_s,
            )
        return _shared_health


def get_shared_rate_limiter() -> RateLimiterRegistry:
    global _shared_rate_limiter
    with _shared_lock:
        if _shared_rate_limiter is None:
            _shared_rate_limiter = RateLimiterRegistry()
        return _shared_rate_limiter


def reset_shared_gateway_state() -> None:
    """Reset process-local health/rate-limiter state (used by tests)."""
    global _shared_health, _shared_rate_limiter
    with _shared_lock:
        _shared_health = None
        _shared_rate_limiter = None


def _utcnow_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# Re-export helper for backward compatibility with existing tests
_extract_json_block = extract_json_object


class LLMConfigurationError(RuntimeError):
    """Raised when provider credentials or settings are missing/invalid."""


class LLMInvocationError(RuntimeError):
    """Raised when a live LLM call fails through the gateway (no silent fallback)."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        retryable: bool = False,
        attempt_chain: list[dict[str, Any]] | None = None,
        error_class: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.retryable = retryable
        self.attempt_chain = attempt_chain or []
        self.error_class = error_class


def compute_estimated_cost_inr(
    *,
    provider: str,
    input_tokens: int | None,
    output_tokens: int | None,
    thinking_tokens: int | None = None,
    settings: Settings | None = None,
) -> tuple[float | None, bool]:
    """Compute estimated INR cost strictly from real token counts and configured pricing."""
    if provider in ("deterministic_dev", "deterministic_tools"):
        return 0.0, True

    cfg = settings or get_settings()
    if input_tokens is None or output_tokens is None or not cfg.pricing_configured:
        return None, False

    assert cfg.gemini_input_cost_per_1m_usd is not None
    assert cfg.gemini_output_cost_per_1m_usd is not None
    assert cfg.usd_to_inr is not None

    billable_output = output_tokens + (thinking_tokens or 0)
    usd = (
        (input_tokens / 1_000_000.0) * cfg.gemini_input_cost_per_1m_usd
        + (billable_output / 1_000_000.0) * cfg.gemini_output_cost_per_1m_usd
    )
    return round(usd * cfg.usd_to_inr, 6), True


@dataclass
class TokenUsage:
    provider: str = "deterministic_dev"
    model: str = "deterministic_rules"
    input_tokens: int | None = None
    output_tokens: int | None = None
    thinking_tokens: int | None = None
    total_tokens: int | None = None
    usage_available: bool = False

    def estimated_cost_inr(self, settings: Settings | None = None) -> tuple[float | None, bool]:
        return compute_estimated_cost_inr(
            provider=self.provider,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            thinking_tokens=self.thinking_tokens,
            settings=settings,
        )

    def to_dict(self, settings: Settings | None = None) -> dict[str, Any]:
        cost, cost_avail = self.estimated_cost_inr(settings)
        return {
            "provider": self.provider,
            "model": self.model,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "thinking_tokens": self.thinking_tokens,
            "total_tokens": self.total_tokens,
            "usage_available": self.usage_available,
            "estimated_cost_inr": cost,
            "cost_available": cost_avail,
            "cost_is_estimate": self.provider not in ("deterministic_dev", "deterministic_tools"),
        }


@dataclass
class LLMProvenance:
    provider: str
    mode: str
    model_id: str | None
    timestamp: str = field(default_factory=_utcnow_iso)
    usage_available: bool = False
    input_tokens: int | None = None
    output_tokens: int | None = None
    thinking_tokens: int | None = None
    total_tokens: int | None = None
    estimated_cost_inr: float | None = None
    cost_available: bool = False
    cost_is_estimate: bool = False
    cost_source: str = "unavailable"
    latency_ms: float = 0.0
    call_count: int = 1
    attempts_total: int = 1
    task_profile: str = "reasoning_medium"
    failover_triggered: bool = False
    attempt_chain: list[dict[str, Any]] = field(default_factory=list)
    model_requested: str | None = None
    routing_reason: str = ""
    retry_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "mode": self.mode,
            "model_requested": self.model_requested,
            "model_id": self.model_id,
            "task_profile": self.task_profile,
            "routing_reason": self.routing_reason,
            "failover_triggered": self.failover_triggered,
            "retry_count": self.retry_count,
            "attempt_chain": self.attempt_chain,
            "timestamp": self.timestamp,
            "usage_available": self.usage_available,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "thinking_tokens": self.thinking_tokens,
            "total_tokens": self.total_tokens,
            "estimated_cost_inr": self.estimated_cost_inr,
            "cost_available": self.cost_available,
            "cost_is_estimate": self.cost_is_estimate,
            "cost_source": self.cost_source,
            "latency_ms": round(self.latency_ms, 3),
            "call_count": self.call_count,
            "attempts_total": self.attempts_total,
        }


def merge_provenance(
    entries: list[dict[str, Any]],
    *,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Merge provenance across multiple LangGraph node invocations honestly."""
    if not entries:
        return LLMProvenance(
            provider="deterministic_dev",
            mode="deterministic_dev",
            model_id=None,
            estimated_cost_inr=0.0,
            cost_available=True,
            cost_source="deterministic_no_llm",
            call_count=0,
            attempts_total=0,
        ).to_dict()

    last = entries[-1]
    provider = str(last.get("provider", "deterministic_dev"))
    mode = str(last.get("mode", provider))
    model_id = last.get("model_id")
    all_usage_available = all(bool(e.get("usage_available", False)) for e in entries)

    def _sum_opt(key: str) -> int | None:
        vals = [e.get(key) for e in entries]
        if not vals or any(v is None for v in vals):
            return None
        return sum(int(v) for v in vals)

    in_tok = _sum_opt("input_tokens") if all_usage_available else None
    out_tok = _sum_opt("output_tokens") if all_usage_available else None
    think_tok = _sum_opt("thinking_tokens")
    total_tok = _sum_opt("total_tokens") if all_usage_available else None
    cost, cost_avail = compute_estimated_cost_inr(
        provider=provider,
        input_tokens=in_tok,
        output_tokens=out_tok,
        thinking_tokens=think_tok,
        settings=settings,
    )
    if provider in ("deterministic_dev", "deterministic_tools"):
        cost_source = "deterministic_no_llm"
    elif cost_avail:
        cost_source = "estimate"
    else:
        cost_source = "unavailable"

    combined_chain: list[dict[str, Any]] = []
    for e in entries:
        combined_chain.extend(e.get("attempt_chain") or [])

    return LLMProvenance(
        provider=provider,
        mode=mode,
        model_requested=last.get("model_requested"),
        model_id=model_id,
        task_profile=str(last.get("task_profile", "reasoning_medium")),
        routing_reason=str(last.get("routing_reason", "")),
        failover_triggered=any(bool(e.get("failover_triggered", False)) for e in entries),
        retry_count=sum(int(e.get("retry_count", 0)) for e in entries),
        attempt_chain=combined_chain,
        timestamp=_utcnow_iso(),
        usage_available=all_usage_available,
        input_tokens=in_tok,
        output_tokens=out_tok,
        thinking_tokens=think_tok,
        total_tokens=total_tok,
        estimated_cost_inr=cost,
        cost_available=cost_avail,
        cost_is_estimate=(cost_source == "estimate"),
        cost_source=cost_source,
        latency_ms=round(sum(float(e.get("latency_ms", 0.0)) for e in entries), 3),
        call_count=sum(int(e.get("call_count", 1)) for e in entries),
        attempts_total=sum(int(e.get("attempts_total", 1)) for e in entries),
    ).to_dict()


@dataclass
class StructuredLLMResult:
    data: Any
    provider: str
    execution_mode: str
    model_id: str | None
    provider_notice: str
    usage: TokenUsage = field(default_factory=TokenUsage)
    latency_ms: float = 0.0
    estimated_cost_inr: float | None = None
    cost_available: bool = False
    cost_source: str = "unavailable"
    usage_available: bool = False
    attempts: int = 1
    timestamp: str = field(default_factory=_utcnow_iso)
    task_profile: str = "reasoning_medium"
    failover_triggered: bool = False
    attempt_chain: list[dict[str, Any]] = field(default_factory=list)
    model_requested: str | None = None
    routing_reason: str = ""
    retry_count: int = 0

    def to_provenance(self) -> LLMProvenance:
        return LLMProvenance(
            provider=self.provider,
            mode=self.execution_mode,
            model_requested=self.model_requested,
            model_id=self.model_id,
            task_profile=self.task_profile,
            routing_reason=self.routing_reason,
            failover_triggered=self.failover_triggered,
            retry_count=self.retry_count,
            attempt_chain=self.attempt_chain,
            timestamp=self.timestamp,
            usage_available=self.usage_available,
            input_tokens=self.usage.input_tokens,
            output_tokens=self.usage.output_tokens,
            thinking_tokens=self.usage.thinking_tokens,
            total_tokens=self.usage.total_tokens,
            estimated_cost_inr=self.estimated_cost_inr,
            cost_available=self.cost_available,
            cost_is_estimate=(self.cost_source == "estimate"),
            cost_source=self.cost_source,
            latency_ms=self.latency_ms,
            call_count=1 if self.provider != "deterministic_dev" else 0,
            attempts_total=self.attempts,
        )


class LLMService:
    """Backward-compatible facade delegating all calls through ModelRouter."""

    def __init__(self, settings: Settings | None = None, gemini_client: Any = None) -> None:
        self.settings = settings or get_settings()
        use_isolated = settings is not None or gemini_client is not None
        health = (
            GatewayHealthTracker(
                failure_threshold=self.settings.llm_circuit_failure_threshold,
                cooldown_seconds=self.settings.llm_circuit_cooldown_s,
            )
            if use_isolated
            else get_shared_health(self.settings)
        )
        limiter = RateLimiterRegistry() if use_isolated else get_shared_rate_limiter()

        if gemini_client is not None:
            from app.services.llm_gateway.registry import build_catalog

            providers, _ = build_catalog(self.settings)
            adapters = {
                "gemini": GeminiAdapter(providers["gemini"], client=gemini_client),
                "openrouter": OpenAICompatibleAdapter(providers["openrouter"]),
                "ollama": OpenAICompatibleAdapter(providers["ollama"]),
                "openai_compatible": OpenAICompatibleAdapter(providers["openai_compatible"]),
                "deterministic_dev": DeterministicAdapter(),
            }
            self.router = ModelRouter(
                self.settings, health=health, rate_limiter=limiter, adapters=adapters
            )
        else:
            self.router = ModelRouter(self.settings, health=health, rate_limiter=limiter)

    def get_status(self) -> dict[str, Any]:
        mode, notice = self.settings.resolve_llm_provider()
        configured_model = (
            self.settings.gemini_model
            if mode == "gemini"
            else self.settings.openai_compatible_model
            if mode == "openai_compatible"
            else None
        )
        configured_provider = self.settings.llm_provider.strip().lower() or "auto"
        credentials_configured = (
            bool(self.settings.gemini_api_key.strip())
            if mode == "gemini" or configured_provider == "gemini"
            else bool(self.settings.openai_compatible_api_key.strip())
            if mode == "openai_compatible" or configured_provider in ("openai_compatible", "openai")
            else False
        )
        return {
            "mode": mode,
            "configured_provider": configured_provider,
            "configured": mode != "unconfigured",
            "credentials_configured": credentials_configured,
            "is_live_llm": mode in ("gemini", "openai_compatible"),
            "model": configured_model,
            "notice": notice,
            "pricing_configured": self.settings.pricing_configured,
            "pricing_assumptions": {
                "currency": "INR",
                "usd_to_inr": self.settings.usd_to_inr,
                "gemini_input_cost_per_1m_usd": self.settings.gemini_input_cost_per_1m_usd,
                "gemini_output_cost_per_1m_usd": self.settings.gemini_output_cost_per_1m_usd,
                "note": (
                    "Configured rates produce estimated INR costs only (not billed invoices)."
                    if self.settings.pricing_configured
                    else "Pricing rates not configured; live LLM cost will report as unavailable."
                ),
            },
            "gateway": self.router.get_diagnostics(),
        }

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
        task_profile: TaskProfile = TaskProfile.REASONING_MEDIUM,
        task_type: str = "general",
        require_json_schema: bool = False,
    ) -> StructuredLLMResult:
        mode, notice = self.settings.resolve_llm_provider()
        if mode == "unconfigured":
            raise LLMConfigurationError(notice)

        schema_json = json.dumps(response_model.model_json_schema(), indent=2)
        full_prompt = (
            f"{user_prompt}\n\n"
            f"Return ONLY a valid JSON object matching this exact JSON Schema:\n{schema_json}"
        )

        req = GatewayRequest(
            system_prompt=system_prompt,
            user_prompt=full_prompt,
            response_model=response_model,
            task_profile=task_profile,
            require_json_schema=require_json_schema,
            require_json_mode=True,
            task_type=task_type,
        )

        try:
            g_res = self.router.route(req)
        except GatewayRoutingError as exc:
            err_cls = exc.error_class.value if exc.error_class else None
            retryable = exc.error_class in (
                ErrorClass.TRANSIENT_SERVER,
                ErrorClass.NETWORK_TIMEOUT,
                ErrorClass.RATE_LIMIT,
            )
            raise LLMInvocationError(
                str(exc),
                status_code=exc.status_code,
                retryable=retryable,
                attempt_chain=[a.to_dict() for a in exc.attempt_chain],
                error_class=err_cls,
            ) from exc

        usage = TokenUsage(
            provider=g_res.provider,
            model=g_res.model_id or "deterministic_rules",
            input_tokens=g_res.input_tokens,
            output_tokens=g_res.output_tokens,
            thinking_tokens=g_res.thinking_tokens,
            total_tokens=g_res.total_tokens,
            usage_available=g_res.usage_available,
        )
        return StructuredLLMResult(
            data=g_res.data,
            provider=g_res.provider,
            execution_mode=g_res.execution_mode,
            model_requested=g_res.model_requested,
            model_id=g_res.model_id,
            provider_notice=g_res.provider_notice or notice,
            usage=usage,
            latency_ms=g_res.latency_ms,
            estimated_cost_inr=g_res.estimated_cost_inr,
            cost_available=g_res.cost_available,
            cost_source=g_res.cost_source,
            usage_available=g_res.usage_available,
            attempts=max(1, len([a for a in g_res.attempt_chain if a.status != "skipped"])),
            timestamp=g_res.timestamp,
            task_profile=g_res.task_profile,
            failover_triggered=g_res.failover_triggered,
            attempt_chain=[a.to_dict() for a in g_res.attempt_chain],
            routing_reason=g_res.routing_reason,
            retry_count=g_res.retry_count,
        )
