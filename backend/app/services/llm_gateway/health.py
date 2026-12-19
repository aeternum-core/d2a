"""Separate provider-level and model-level health tracking with per-model circuit breakers.

Scope notice (Phase 1):
State is stored in-memory and process-local per FastAPI/Uvicorn worker.
Run a single Uvicorn worker for consistent rate limiting and circuit breaking in Phase 1.
The HealthTracker interface is intentionally self-contained so a shared store (e.g. Redis)
can be swapped in for multi-worker deployments later.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from app.services.llm_gateway.types import CircuitState, ErrorClass


@dataclass
class ProviderHealthState:
    provider_id: str
    healthy: bool = True
    unhealthy_reason: str | None = None
    unhealthy_since: float | None = None
    request_count: int = 0
    failure_count: int = 0


@dataclass
class ModelHealthState:
    provider_id: str
    model_id: str
    circuit_state: CircuitState = CircuitState.CLOSED
    permanently_unavailable: bool = False
    unavailable_reason: str | None = None
    cooldown_until: float = 0.0
    consecutive_failures: int = 0
    half_open_probe_in_flight: bool = False
    request_count: int = 0
    success_count: int = 0
    failure_count: int = 0
    fallback_count: int = 0
    input_tokens_total: int = 0
    output_tokens_total: int = 0
    known_cost_inr_total: float = 0.0
    has_known_cost: bool = False
    last_error_class: str | None = None
    last_error_message: str | None = None
    latencies_ms: deque[float] = field(default_factory=lambda: deque(maxlen=50))

    @property
    def avg_latency_ms(self) -> float | None:
        if not self.latencies_ms:
            return None
        return round(sum(self.latencies_ms) / len(self.latencies_ms), 2)


class GatewayHealthTracker:
    """Thread-safe, process-local provider and model health & circuit breaker manager."""

    def __init__(
        self,
        *,
        failure_threshold: int = 2,
        cooldown_seconds: float = 60.0,
        default_rate_limit_cooldown_seconds: float = 30.0,
    ) -> None:
        self._lock = threading.Lock()
        self._failure_threshold = max(1, failure_threshold)
        self._cooldown_seconds = max(1.0, cooldown_seconds)
        self._default_rl_cooldown = max(1.0, default_rate_limit_cooldown_seconds)
        self._providers: dict[str, ProviderHealthState] = {}
        self._models: dict[str, ModelHealthState] = {}

    def _provider(self, provider_id: str) -> ProviderHealthState:
        if provider_id not in self._providers:
            self._providers[provider_id] = ProviderHealthState(provider_id=provider_id)
        return self._providers[provider_id]

    def _model(self, provider_id: str, model_id: str) -> ModelHealthState:
        key = f"{provider_id}:{model_id}"
        if key not in self._models:
            self._models[key] = ModelHealthState(provider_id=provider_id, model_id=model_id)
        return self._models[key]

    def can_attempt(self, provider_id: str, model_id: str) -> tuple[bool, str | None]:
        """Check provider health, model availability, cooldown, and circuit state."""
        now = time.monotonic()
        with self._lock:
            p = self._provider(provider_id)
            if not p.healthy:
                return False, f"provider_unhealthy: {p.unhealthy_reason or 'auth/config failure'}"

            m = self._model(provider_id, model_id)
            if m.permanently_unavailable:
                return False, f"model_unavailable: {m.unavailable_reason or '404 model not found'}"

            if m.cooldown_until > now:
                remaining = round(m.cooldown_until - now, 1)
                return False, f"rate_limit_cooldown ({remaining}s remaining)"

            if m.circuit_state == CircuitState.OPEN:
                if now >= m.cooldown_until:
                    m.circuit_state = CircuitState.HALF_OPEN
                    m.half_open_probe_in_flight = True
                    return True, "half_open_probe"
                return False, "circuit_open"

            if m.circuit_state == CircuitState.HALF_OPEN:
                if m.half_open_probe_in_flight:
                    return False, "half_open_probe_in_flight"
                m.half_open_probe_in_flight = True
                return True, "half_open_probe"

            return True, None

    def record_success(
        self,
        provider_id: str,
        model_id: str,
        *,
        latency_ms: float,
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        cost_inr: float | None = None,
    ) -> None:
        with self._lock:
            p = self._provider(provider_id)
            p.request_count += 1
            m = self._model(provider_id, model_id)
            m.request_count += 1
            m.success_count += 1
            m.consecutive_failures = 0
            m.circuit_state = CircuitState.CLOSED
            m.half_open_probe_in_flight = False
            m.cooldown_until = 0.0
            m.last_error_class = None
            m.last_error_message = None
            m.latencies_ms.append(latency_ms)
            if input_tokens is not None:
                m.input_tokens_total += input_tokens
            if output_tokens is not None:
                m.output_tokens_total += output_tokens
            if cost_inr is not None:
                m.known_cost_inr_total = round(m.known_cost_inr_total + cost_inr, 6)
                m.has_known_cost = True

    def record_fallback_used(self, provider_id: str, model_id: str) -> None:
        with self._lock:
            self._model(provider_id, model_id).fallback_count += 1

    def record_error(
        self,
        provider_id: str,
        model_id: str,
        *,
        error_class: ErrorClass,
        message: str,
        retry_after_s: float | None = None,
    ) -> None:
        """Apply strict error-specific health transitions (never over-trip sibling models)."""
        now = time.monotonic()
        with self._lock:
            p = self._provider(provider_id)
            p.request_count += 1
            p.failure_count += 1
            m = self._model(provider_id, model_id)
            m.request_count += 1
            m.failure_count += 1
            m.last_error_class = error_class.value
            m.last_error_message = message[:300]
            m.half_open_probe_in_flight = False

            if error_class == ErrorClass.AUTH_CONFIG:
                # Provider-wide auth/config error: disable provider only
                p.healthy = False
                p.unhealthy_reason = message[:200]
                p.unhealthy_since = now
                return

            if error_class == ErrorClass.MODEL_UNAVAILABLE:
                # Model-specific 404: disable ONLY this model; siblings stay healthy
                m.permanently_unavailable = True
                m.unavailable_reason = message[:200]
                return

            if error_class == ErrorClass.RATE_LIMIT:
                # 429: cooldown ONLY this model for Retry-After window; do NOT disable provider
                wait_s = retry_after_s if retry_after_s is not None else self._default_rl_cooldown
                m.cooldown_until = max(m.cooldown_until, now + max(wait_s, 1.0))
                return

            if error_class in (ErrorClass.VALIDATION_ERROR, ErrorClass.BUSINESS_ERROR):
                # Never trip circuit breakers on schema/validation or domain errors!
                return

            # TRANSIENT_SERVER (503/5xx) or NETWORK_TIMEOUT -> model-level circuit breaker
            m.consecutive_failures += 1
            if m.circuit_state == CircuitState.HALF_OPEN or m.consecutive_failures >= self._failure_threshold:
                m.circuit_state = CircuitState.OPEN
                m.cooldown_until = now + (retry_after_s or self._cooldown_seconds)

    def get_model_avg_latency(self, provider_id: str, model_id: str) -> float | None:
        with self._lock:
            m = self._models.get(f"{provider_id}:{model_id}")
            return m.avg_latency_ms if m else None

    def get_model_snapshot(self, provider_id: str, model_id: str) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            m = self._model(provider_id, model_id)
            return {
                "provider_id": provider_id,
                "model_id": model_id,
                "circuit_state": m.circuit_state.value,
                "permanently_unavailable": m.permanently_unavailable,
                "cooldown_remaining_s": round(max(0.0, m.cooldown_until - now), 1),
                "request_count": m.request_count,
                "success_count": m.success_count,
                "failure_count": m.failure_count,
                "fallback_count": m.fallback_count,
                "avg_latency_ms": m.avg_latency_ms,
                "input_tokens_total": m.input_tokens_total,
                "output_tokens_total": m.output_tokens_total,
                "known_cost_inr_total": m.known_cost_inr_total if m.has_known_cost else None,
                "last_error_class": m.last_error_class,
                "last_error_message": m.last_error_message,
            }

    def get_provider_snapshot(self, provider_id: str) -> dict[str, Any]:
        with self._lock:
            p = self._provider(provider_id)
            return {
                "provider_id": provider_id,
                "healthy": p.healthy,
                "unhealthy_reason": p.unhealthy_reason,
                "request_count": p.request_count,
                "failure_count": p.failure_count,
            }

    def snapshot_all(self) -> dict[str, Any]:
        with self._lock:
            providers = {
                pid: {
                    "provider_id": p.provider_id,
                    "healthy": p.healthy,
                    "unhealthy_reason": p.unhealthy_reason,
                    "request_count": p.request_count,
                    "failure_count": p.failure_count,
                }
                for pid, p in self._providers.items()
            }
            now = time.monotonic()
            models = {
                key: {
                    "provider_id": m.provider_id,
                    "model_id": m.model_id,
                    "circuit_state": m.circuit_state.value,
                    "permanently_unavailable": m.permanently_unavailable,
                    "cooldown_remaining_s": round(max(0.0, m.cooldown_until - now), 1),
                    "request_count": m.request_count,
                    "success_count": m.success_count,
                    "failure_count": m.failure_count,
                    "fallback_count": m.fallback_count,
                    "avg_latency_ms": m.avg_latency_ms,
                    "input_tokens_total": m.input_tokens_total,
                    "output_tokens_total": m.output_tokens_total,
                    "known_cost_inr_total": m.known_cost_inr_total if m.has_known_cost else None,
                    "last_error_class": m.last_error_class,
                }
                for key, m in self._models.items()
            }
        return {
            "scope": "process_local",
            "providers": providers,
            "models": models,
        }
