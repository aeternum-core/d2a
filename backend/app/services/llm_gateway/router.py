"""Central intelligent ModelRouter with capability filtering, deadlines, budgets,
separate retry vs fallback accounting, and zero silent deterministic/paid fallback.
"""

from __future__ import annotations

import json
import random
import time
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Any

from pydantic import ValidationError

from app.config import Settings
from app.services.llm_gateway.adapters.base import (
    LLMProviderAdapter,
    extract_json_object,
    sanitize_secret_text,
)
from app.services.llm_gateway.adapters.deterministic_adapter import DeterministicAdapter
from app.services.llm_gateway.adapters.gemini_adapter import GeminiAdapter
from app.services.llm_gateway.adapters.openai_compat_adapter import OpenAICompatibleAdapter
from app.services.llm_gateway.health import GatewayHealthTracker
from app.services.llm_gateway.rate_limiter import RateLimitExceededError, RateLimiterRegistry
from app.services.llm_gateway.registry import build_catalog
from app.services.llm_gateway.types import (
    AdapterError,
    AdapterResponse,
    AttemptRecord,
    CancellationToken,
    CostSource,
    ErrorClass,
    GatewayRequest,
    GatewayResult,
    GatewayRoutingError,
    ModelConfig,
    ProviderConfig,
    TaskProfile,
)
from app.utils.logging import get_logger

logger = get_logger(__name__)


class _AttemptDeadlineError(Exception):
    """Internal signal raised when hard wall-clock cancellation triggers."""


def _invoke_and_validate_with_deadline(
    *,
    adapter: LLMProviderAdapter,
    call_req: GatewayRequest,
    model: ModelConfig,
    timeout_s: float,
    cancel_token: CancellationToken,
    api_key: str,
) -> tuple[AdapterResponse, Any]:
    """Execute provider call AND JSON/Pydantic parsing under a hard wall-clock deadline."""

    def _work() -> tuple[AdapterResponse, Any]:
        resp = adapter.invoke(call_req, model)
        if cancel_token.is_cancelled:
            raise AdapterError(
                f"{model.provider_id} model '{model.model_id}' cancelled before validation.",
                error_class=ErrorClass.NETWORK_TIMEOUT,
                status_code=504,
                provider=model.provider_id,
                model_id=model.model_id,
            )
        try:
            json_str = extract_json_object(resp.raw_text)
            validated = call_req.response_model.model_validate_json(json_str)
        except (ValueError, json.JSONDecodeError, ValidationError) as val_exc:
            safe_val = sanitize_secret_text(str(val_exc), (api_key,))
            raise AdapterError(
                f"Structured output validation failed for {call_req.response_model.__name__}: {safe_val}",
                error_class=ErrorClass.VALIDATION_ERROR,
                provider=model.provider_id,
                model_id=model.model_id,
            ) from val_exc
        return resp, validated

    pool = ThreadPoolExecutor(max_workers=1)
    future = pool.submit(_work)
    try:
        result = future.result(timeout=max(float(timeout_s), 0.01))
    except FuturesTimeoutError as exc:
        cancel_token.cancel()
        future.cancel()
        pool.shutdown(wait=False, cancel_futures=True)
        raise _AttemptDeadlineError(
            f"{model.provider_id}/{model.model_id} exceeded hard timeout ({timeout_s:.2f}s); request cancelled."
        ) from exc
    else:
        pool.shutdown(wait=False)
        return result


def estimate_cost_inr(
    *,
    provider_id: str,
    model: ModelConfig,
    input_tokens: int | None,
    output_tokens: int | None,
    thinking_tokens: int | None,
    provider_reported_cost_usd: float | None,
    usd_to_inr: float | None,
) -> tuple[float | None, bool, CostSource]:
    """Honest INR cost calculation — never fabricates ₹0.00 for unpriced cloud calls."""
    if provider_id in ("deterministic_dev", "deterministic_tools"):
        return 0.0, True, "deterministic_no_llm"

    if provider_reported_cost_usd is not None and usd_to_inr is not None and usd_to_inr > 0:
        return round(provider_reported_cost_usd * usd_to_inr, 6), True, "provider_reported"

    if (
        input_tokens is None
        or output_tokens is None
        or model.input_cost_per_1m_usd is None
        or model.output_cost_per_1m_usd is None
        or usd_to_inr is None
        or usd_to_inr <= 0
    ):
        return None, False, "unavailable"

    billable_out = output_tokens + (thinking_tokens or 0)
    usd = (
        (input_tokens / 1_000_000.0) * model.input_cost_per_1m_usd
        + (billable_out / 1_000_000.0) * model.output_cost_per_1m_usd
    )
    return round(usd * usd_to_inr, 6), True, "estimate"


class ModelRouter:
    """Central pure-execution router enforcing policy, capabilities, health, and budgets."""

    def __init__(
        self,
        settings: Settings,
        *,
        health: GatewayHealthTracker | None = None,
        rate_limiter: RateLimiterRegistry | None = None,
        adapters: dict[str, LLMProviderAdapter] | None = None,
        sleep_fn: Any = time.sleep,
    ) -> None:
        self.settings = settings
        self.providers: dict[str, ProviderConfig]
        self.models: list[ModelConfig]
        self.providers, self.models = build_catalog(settings)
        self.health = health or GatewayHealthTracker(
            failure_threshold=settings.llm_circuit_failure_threshold,
            cooldown_seconds=settings.llm_circuit_cooldown_s,
        )
        self.rate_limiter = rate_limiter or RateLimiterRegistry()
        self._sleep = sleep_fn
        self._budget_spent_inr: float = 0.0

        if adapters is not None:
            self.adapters = adapters
        else:
            self.adapters = {
                "gemini": GeminiAdapter(self.providers["gemini"]),
                "openrouter": OpenAICompatibleAdapter(self.providers["openrouter"]),
                "ollama": OpenAICompatibleAdapter(self.providers["ollama"]),
                "openai_compatible": OpenAICompatibleAdapter(self.providers["openai_compatible"]),
                "deterministic_dev": DeterministicAdapter(),
            }

    def timeout_for_profile(self, profile: TaskProfile) -> float:
        if profile == TaskProfile.STRUCTURED_FAST:
            return self.settings.llm_timeout_structured_fast_s
        if profile == TaskProfile.REASONING_HEAVY:
            return self.settings.llm_timeout_reasoning_heavy_s
        return self.settings.llm_timeout_reasoning_medium_s

    def _select_candidates(
        self, request: GatewayRequest, requested_provider: str
    ) -> tuple[list[ModelConfig], list[AttemptRecord], str]:
        """Filter strictly by capability, policy, paid opt-in, and health; then rank."""
        skipped: list[AttemptRecord] = []
        candidates: list[ModelConfig] = []

        if requested_provider == "deterministic_dev":
            det = [m for m in self.models if m.provider_id == "deterministic_dev"]
            return det, skipped, "explicit deterministic_dev mode"

        allow_cross = self.settings.llm_allow_cross_provider_fallback
        allow_paid = self.settings.llm_allow_paid_fallback
        free_only = self.settings.llm_free_only_mode

        for model in self.models:
            # NEVER include deterministic_dev as a silent fallback for live routing!
            if model.provider_id == "deterministic_dev":
                continue

            prov = self.providers.get(model.provider_id)
            if not prov or not prov.enabled:
                continue

            # Explicit provider pinning unless cross-provider fallback is enabled
            if requested_provider not in ("", "auto") and model.provider_id != requested_provider:
                if not allow_cross:
                    continue

            # Authoritative free-only / paid-provider safety guard (NO primary exemption in free-only mode)
            is_paid_model = prov.is_paid or not model.capabilities.is_free_tier
            if is_paid_model:
                is_explicit_primary = (requested_provider == model.provider_id)
                if free_only:
                    skipped.append(
                        AttemptRecord(
                            provider=model.provider_id,
                            model_id=model.model_id,
                            attempt_number=0,
                            kind="primary" if is_explicit_primary else "fallback",
                            status="skipped",
                            error_class=ErrorClass.AUTH_CONFIG.value,
                            message="Blocked by LLM_FREE_ONLY_MODE policy (paid model).",
                        )
                    )
                    continue
                if not is_explicit_primary and not allow_paid:
                    skipped.append(
                        AttemptRecord(
                            provider=model.provider_id,
                            model_id=model.model_id,
                            attempt_number=0,
                            kind="fallback",
                            status="skipped",
                            error_class=ErrorClass.AUTH_CONFIG.value,
                            message="Blocked: LLM_ALLOW_PAID_FALLBACK is false.",
                        )
                    )
                    continue

            # Capability filtering FIRST (before ranking)
            caps = model.capabilities
            if request.require_json_schema and not caps.supports_json_schema:
                skipped.append(
                    AttemptRecord(
                        provider=model.provider_id,
                        model_id=model.model_id,
                        attempt_number=0,
                        kind="fallback",
                        status="skipped",
                        error_class=ErrorClass.VALIDATION_ERROR.value,
                        message="Skipped: model lacks required supports_json_schema capability.",
                    )
                )
                continue
            if request.require_tools and not caps.supports_tools:
                skipped.append(
                    AttemptRecord(
                        provider=model.provider_id,
                        model_id=model.model_id,
                        attempt_number=0,
                        kind="fallback",
                        status="skipped",
                        error_class=ErrorClass.VALIDATION_ERROR.value,
                        message="Skipped: model lacks required supports_tools capability.",
                    )
                )
                continue
            if request.min_context_tokens > caps.max_context_tokens:
                skipped.append(
                    AttemptRecord(
                        provider=model.provider_id,
                        model_id=model.model_id,
                        attempt_number=0,
                        kind="fallback",
                        status="skipped",
                        error_class=ErrorClass.VALIDATION_ERROR.value,
                        message="Skipped: context window below requirement.",
                    )
                )
                continue
            if request.task_profile not in model.allowed_profiles:
                continue

            # Health & circuit breaker check
            ok, reason = self.health.can_attempt(model.provider_id, model.model_id)
            if not ok:
                skipped.append(
                    AttemptRecord(
                        provider=model.provider_id,
                        model_id=model.model_id,
                        attempt_number=0,
                        kind="fallback",
                        status="skipped",
                        message=f"Skipped: {reason}",
                    )
                )
                continue

            candidates.append(model)

        # Rank by: explicit primary provider match, priority, observed avg latency (tie-breaker)
        def _rank_key(m: ModelConfig) -> tuple[int, int, float]:
            is_primary = 0 if (requested_provider and m.provider_id == requested_provider) else 1
            tier_bonus = 0
            if request.task_profile == TaskProfile.STRUCTURED_FAST and m.capabilities.reasoning_tier == "fast":
                tier_bonus = -5
            elif request.task_profile == TaskProfile.REASONING_HEAVY and m.capabilities.reasoning_tier == "heavy":
                tier_bonus = -5
            avg_lat = self.health.get_model_avg_latency(m.provider_id, m.model_id)
            return (is_primary, m.priority + tier_bonus, avg_lat if avg_lat is not None else 999999.0)

        candidates.sort(key=_rank_key)
        reason_str = (
            f"profile={request.task_profile.value}; candidates={len(candidates)}; "
            f"cross_provider_fallback={allow_cross}; free_only={free_only}"
        )
        return candidates, skipped, reason_str

    def route(self, request: GatewayRequest) -> GatewayResult:
        """Execute request through the central router with single shared attempt budget."""
        requested_provider = self.settings.llm_provider.strip().lower()

        # Check explicit budget cap before making any cloud calls
        budget_limit = self.settings.llm_budget_inr_limit
        if budget_limit is not None and requested_provider != "deterministic_dev":
            if self._budget_spent_inr >= budget_limit:
                raise GatewayRoutingError(
                    f"Configured INR budget limit reached ({self._budget_spent_inr:.4f} >= {budget_limit:.4f}).",
                    error_class=ErrorClass.AUTH_CONFIG,
                )

        # Explicit deterministic dev mode (offline, zero network calls)
        if requested_provider == "deterministic_dev":
            return GatewayResult(
                data=None,
                provider="deterministic_dev",
                execution_mode="deterministic_dev",
                model_requested="deterministic_rules",
                model_id=None,
                task_profile=request.task_profile.value,
                task_type=request.task_type,
                routing_reason="Explicit LLM_PROVIDER=deterministic_dev (offline, zero network calls).",
                failover_triggered=False,
                attempt_chain=[],
                retry_count=0,
                finish_reason="DETERMINISTIC",
                input_tokens=None,
                output_tokens=None,
                thinking_tokens=None,
                total_tokens=None,
                usage_available=False,
                latency_ms=0.0,
                estimated_cost_inr=0.0,
                cost_available=True,
                cost_source="deterministic_no_llm",
                provider_health=self.health.get_provider_snapshot("deterministic_dev"),
                model_health=self.health.get_model_snapshot("deterministic_dev", "deterministic_rules"),
                provider_notice="Explicitly configured in Deterministic Development Mode (no live LLM calls).",
            )

        candidates, skipped, routing_reason = self._select_candidates(request, requested_provider)

        # If auto-mode with no live keys and deterministic dev allowed
        if not candidates and requested_provider in ("", "auto") and self.settings.allow_deterministic_dev_mode:
            if not any(p.enabled for pid, p in self.providers.items() if pid != "deterministic_dev"):
                return GatewayResult(
                    data=None,
                    provider="deterministic_dev",
                    execution_mode="deterministic_dev",
                    model_requested="deterministic_rules",
                    model_id=None,
                    task_profile=request.task_profile.value,
                    task_type=request.task_type,
                    routing_reason="No live provider credentials configured; ALLOW_DETERMINISTIC_DEV_MODE=true.",
                    failover_triggered=False,
                    attempt_chain=skipped,
                    retry_count=0,
                    finish_reason="DETERMINISTIC",
                    input_tokens=None,
                    output_tokens=None,
                    thinking_tokens=None,
                    total_tokens=None,
                    usage_available=False,
                    latency_ms=0.0,
                    estimated_cost_inr=0.0,
                    cost_available=True,
                    cost_source="deterministic_no_llm",
                    provider_notice="No LLM API key configured; running in explicitly labeled Deterministic Development Mode.",
                )

        if not candidates:
            detail_parts = [s.message for s in skipped if s.message]
            suffix = f" ({'; '.join(detail_parts[:4])})" if detail_parts else ""
            raise GatewayRoutingError(
                f"No healthy/capable live LLM model available for profile='{request.task_profile.value}' "
                f"(provider='{requested_provider or 'auto'}').{suffix}",
                attempt_chain=skipped,
                error_class=ErrorClass.AUTH_CONFIG,
            )

        attempt_chain: list[AttemptRecord] = list(skipped)
        workflow_start = time.monotonic()
        workflow_deadline = workflow_start + self.settings.llm_workflow_deadline_s
        total_budget = max(1, self.settings.llm_total_attempt_budget)
        max_same_model_retries = min(self.settings.llm_max_retries, 2)
        base_timeout = self.timeout_for_profile(request.task_profile)
        attempts_used = 0
        retry_count = 0
        first_candidate_key = candidates[0].key
        last_err: AdapterError | None = None
        workflow_deadline_exceeded = False

        for cand_idx, model in enumerate(candidates):
            if attempts_used >= total_budget or workflow_deadline_exceeded:
                break
            remaining_deadline = workflow_deadline - time.monotonic()
            if remaining_deadline <= 0.0:
                workflow_deadline_exceeded = True
                attempt_chain.append(
                    AttemptRecord(
                        provider=model.provider_id,
                        model_id=model.model_id,
                        attempt_number=attempts_used,
                        kind="fallback" if cand_idx > 0 else "primary",
                        status="skipped",
                        error_class=ErrorClass.NETWORK_TIMEOUT.value,
                        status_code=504,
                        message="Overall workflow deadline exhausted before attempt start.",
                    )
                )
                break

            prov = self.providers[model.provider_id]
            adapter = self.adapters.get(model.provider_id)
            if adapter is None:
                continue

            is_fallback_model = (cand_idx > 0) or (model.key != first_candidate_key)
            current_prompt = request.user_prompt
            same_model_attempts = 0
            max_for_this_model = 1 + max_same_model_retries

            while same_model_attempts < max_for_this_model and attempts_used < total_budget:
                remaining_deadline = workflow_deadline - time.monotonic()
                if remaining_deadline <= 0.0:
                    workflow_deadline_exceeded = True
                    attempt_chain.append(
                        AttemptRecord(
                            provider=model.provider_id,
                            model_id=model.model_id,
                            attempt_number=attempts_used,
                            kind="retry" if same_model_attempts > 0 else ("fallback" if is_fallback_model else "primary"),
                            status="skipped",
                            error_class=ErrorClass.NETWORK_TIMEOUT.value,
                            status_code=504,
                            message="Overall workflow deadline exhausted before attempt start.",
                        )
                    )
                    break

                # Enforce local sliding-window RPM
                rpm_cap = model.rpm_limit or prov.rpm_limit
                rpm_ok, retry_after = self.rate_limiter.check_and_reserve(model.key, rpm_limit=rpm_cap)
                if not rpm_ok:
                    self.health.record_error(
                        model.provider_id,
                        model.model_id,
                        error_class=ErrorClass.RATE_LIMIT,
                        message=f"Local RPM limit ({rpm_cap}/min) reached.",
                        retry_after_s=retry_after,
                    )
                    attempt_chain.append(
                        AttemptRecord(
                            provider=model.provider_id,
                            model_id=model.model_id,
                            attempt_number=attempts_used,
                            kind="fallback" if is_fallback_model else "primary",
                            status="skipped",
                            error_class=ErrorClass.RATE_LIMIT.value,
                            retry_after_s=retry_after,
                            message=f"Local RPM limit ({rpm_cap}/min) reached.",
                        )
                    )
                    break  # Move to next fallback candidate

                attempts_used += 1
                same_model_attempts += 1
                if same_model_attempts > 1:
                    retry_count += 1
                kind = "retry" if same_model_attempts > 1 else ("fallback" if is_fallback_model else "primary")
                req_timeout = min(prov.timeout_override_s or base_timeout, remaining_deadline)
                hit_workflow_cap = (req_timeout >= remaining_deadline - 1e-6)
                cancel_token = CancellationToken()
                call_req = GatewayRequest(
                    system_prompt=request.system_prompt,
                    user_prompt=current_prompt,
                    response_model=request.response_model,
                    task_profile=request.task_profile,
                    require_json_schema=request.require_json_schema,
                    require_json_mode=request.require_json_mode,
                    require_tools=request.require_tools,
                    min_context_tokens=request.min_context_tokens,
                    timeout_s=req_timeout,
                    temperature=request.temperature,
                    max_output_tokens=request.max_output_tokens,
                    task_type=request.task_type,
                    cancel_token=cancel_token,
                )

                conc_cap = model.max_concurrency or prov.max_concurrency
                call_start = time.perf_counter()
                try:
                    with self.rate_limiter.acquire_concurrency(model.key, max_concurrency=conc_cap):
                        resp, validated = _invoke_and_validate_with_deadline(
                            adapter=adapter,
                            call_req=call_req,
                            model=model,
                            timeout_s=req_timeout,
                            cancel_token=cancel_token,
                            api_key=prov.api_key,
                        )

                    cost_inr, cost_avail, cost_source = estimate_cost_inr(
                        provider_id=resp.provider,
                        model=model,
                        input_tokens=resp.input_tokens,
                        output_tokens=resp.output_tokens,
                        thinking_tokens=resp.thinking_tokens,
                        provider_reported_cost_usd=resp.provider_reported_cost_usd,
                        usd_to_inr=self.settings.usd_to_inr,
                    )
                    if cost_inr is not None:
                        self._budget_spent_inr = round(self._budget_spent_inr + cost_inr, 6)

                    self.rate_limiter.record_tokens(model.key, resp.total_tokens)
                    self.health.record_success(
                        model.provider_id,
                        model.model_id,
                        latency_ms=resp.latency_ms,
                        input_tokens=resp.input_tokens,
                        output_tokens=resp.output_tokens,
                        cost_inr=cost_inr,
                    )
                    if is_fallback_model:
                        self.health.record_fallback_used(model.provider_id, model.model_id)

                    attempt_chain.append(
                        AttemptRecord(
                            provider=resp.provider,
                            model_id=resp.model_id,
                            attempt_number=attempts_used,
                            kind=kind,
                            status="success",
                            latency_ms=resp.latency_ms,
                        )
                    )
                    total_latency = round((time.monotonic() - workflow_start) * 1000.0, 3)
                    return GatewayResult(
                        data=validated,
                        provider=resp.provider,
                        execution_mode=resp.provider,
                        model_requested=model.model_id,
                        model_id=resp.model_id,
                        task_profile=request.task_profile.value,
                        task_type=request.task_type,
                        routing_reason=routing_reason,
                        failover_triggered=is_fallback_model,
                        attempt_chain=attempt_chain,
                        retry_count=retry_count,
                        finish_reason=resp.finish_reason,
                        input_tokens=resp.input_tokens,
                        output_tokens=resp.output_tokens,
                        thinking_tokens=resp.thinking_tokens,
                        total_tokens=resp.total_tokens,
                        usage_available=resp.usage_available,
                        latency_ms=total_latency,
                        estimated_cost_inr=cost_inr,
                        cost_available=cost_avail,
                        cost_source=cost_source,
                        provider_health=self.health.get_provider_snapshot(model.provider_id),
                        model_health=self.health.get_model_snapshot(model.provider_id, model.model_id),
                        provider_notice=f"Served by {resp.provider} ({resp.model_id}).",
                    )

                except _AttemptDeadlineError as dl_exc:
                    elapsed_ms = round((time.perf_counter() - call_start) * 1000.0, 3)
                    is_wf_exceeded = hit_workflow_cap or (time.monotonic() >= workflow_deadline - 0.02)
                    msg = (
                        f"Workflow deadline exceeded ({self.settings.llm_workflow_deadline_s:.1f}s); "
                        f"in-flight {model.provider_id}/{model.model_id} cancelled."
                        if is_wf_exceeded
                        else str(dl_exc)
                    )
                    last_err = AdapterError(
                        msg,
                        error_class=ErrorClass.NETWORK_TIMEOUT,
                        status_code=504,
                        provider=model.provider_id,
                        model_id=model.model_id,
                    )
                    self.health.record_error(
                        model.provider_id,
                        model.model_id,
                        error_class=ErrorClass.NETWORK_TIMEOUT,
                        message=msg,
                    )
                    attempt_chain.append(
                        AttemptRecord(
                            provider=model.provider_id,
                            model_id=model.model_id,
                            attempt_number=attempts_used,
                            kind=kind,
                            status="error",
                            error_class=ErrorClass.NETWORK_TIMEOUT.value,
                            status_code=504,
                            latency_ms=elapsed_ms,
                            message=msg,
                        )
                    )
                    logger.warning(
                        "gateway_deadline_cancelled provider=%s model=%s workflow_exceeded=%s elapsed_ms=%.1f",
                        model.provider_id,
                        model.model_id,
                        is_wf_exceeded,
                        elapsed_ms,
                    )
                    if is_wf_exceeded:
                        # Hard stop: NEVER retry or start a fallback after workflow deadline!
                        workflow_deadline_exceeded = True
                        break
                    break  # Per-attempt timeout with workflow time left -> move to next candidate

                except RateLimitExceededError as rl_exc:
                    attempt_chain.append(
                        AttemptRecord(
                            provider=model.provider_id,
                            model_id=model.model_id,
                            attempt_number=attempts_used,
                            kind=kind,
                            status="skipped",
                            error_class=ErrorClass.RATE_LIMIT.value,
                            retry_after_s=rl_exc.retry_after_s,
                            message=str(rl_exc),
                        )
                    )
                    break  # Move to next candidate

                except AdapterError as exc:
                    elapsed_ms = round((time.perf_counter() - call_start) * 1000.0, 3)
                    last_err = exc
                    safe_msg = sanitize_secret_text(str(exc), (prov.api_key,))
                    self.health.record_error(
                        model.provider_id,
                        model.model_id,
                        error_class=exc.error_class,
                        message=safe_msg,
                        retry_after_s=exc.retry_after_s,
                    )
                    attempt_chain.append(
                        AttemptRecord(
                            provider=model.provider_id,
                            model_id=model.model_id,
                            attempt_number=attempts_used,
                            kind=kind,
                            status="error",
                            error_class=exc.error_class.value,
                            status_code=exc.status_code,
                            latency_ms=elapsed_ms,
                            retry_after_s=exc.retry_after_s,
                            message=safe_msg,
                        )
                    )
                    logger.warning(
                        "gateway_attempt_failed provider=%s model=%s class=%s kind=%s msg=%s",
                        model.provider_id,
                        model.model_id,
                        exc.error_class.value,
                        kind,
                        safe_msg,
                    )

                    # Strict error-class transition rules
                    if exc.error_class == ErrorClass.AUTH_CONFIG:
                        # Stop trying sibling models on this unhealthy provider
                        break
                    if exc.error_class in (ErrorClass.MODEL_UNAVAILABLE, ErrorClass.RATE_LIMIT, ErrorClass.BUSINESS_ERROR):
                        # Do NOT retry same model; fall through to next candidate if allowed
                        break
                    if exc.error_class == ErrorClass.VALIDATION_ERROR:
                        # Do NOT waste retries on the same model if truncated at MAX_TOKENS
                        if "truncated" in safe_msg.lower() or "max_tokens" in safe_msg.lower():
                            break
                        # One recoverable validation retry with error feedback; else fallback
                        if same_model_attempts < max_for_this_model and attempts_used < total_budget:
                            current_prompt = (
                                f"{request.user_prompt}\n\n"
                                f"Previous response failed JSON/schema validation:\n{safe_msg}\n"
                                "Return ONLY a valid JSON object matching the exact schema."
                            )
                            continue
                        break

                    # TRANSIENT_SERVER or NETWORK_TIMEOUT: bounded backoff with jitter
                    remaining_after = workflow_deadline - time.monotonic()
                    if remaining_after <= 0.0:
                        workflow_deadline_exceeded = True
                        break
                    if same_model_attempts < max_for_this_model and attempts_used < total_budget:
                        raw_backoff = (
                            exc.retry_after_s
                            if exc.retry_after_s is not None
                            else (0.4 * (2 ** (same_model_attempts - 1)) + random.uniform(0.0, 0.2))
                        )
                        backoff = min(raw_backoff, max(0.0, remaining_after - 0.05))
                        if backoff > 0:
                            self._sleep(backoff)
                        if (workflow_deadline - time.monotonic()) <= 0.0:
                            workflow_deadline_exceeded = True
                            break
                        continue
                    break

        summary_items = [
            f"{a.provider}/{a.model_id} [{a.status}:{a.error_class or 'ok'}]"
            for a in attempt_chain
        ]
        if workflow_deadline_exceeded:
            err_msg = (
                f"Workflow deadline exceeded ({self.settings.llm_workflow_deadline_s:.1f}s): "
                f"{'; '.join(summary_items)}."
                + (f" Last error: {last_err}" if last_err else "")
            )
            raise GatewayRoutingError(
                err_msg,
                attempt_chain=attempt_chain,
                error_class=ErrorClass.NETWORK_TIMEOUT,
                status_code=504,
            )
        err_msg = (
            f"All LLM routing attempts failed ({'; '.join(summary_items)})."
            + (f" Last error: {last_err}" if last_err else "")
        )
        raise GatewayRoutingError(
            err_msg,
            attempt_chain=attempt_chain,
            error_class=last_err.error_class if last_err else None,
            status_code=last_err.status_code if last_err else None,
        )

    def get_diagnostics(self) -> dict[str, Any]:
        """Lightweight read-only gateway status (zero live calls, zero secrets)."""
        snap = self.health.snapshot_all()
        providers_out = {}
        for pid, p in self.providers.items():
            h = snap["providers"].get(pid, {})
            providers_out[pid] = {
                "provider_id": pid,
                "display_name": p.display_name,
                "enabled": p.enabled,
                "is_paid": p.is_paid,
                "healthy": h.get("healthy", True),
                "unhealthy_reason": h.get("unhealthy_reason"),
                "request_count": h.get("request_count", 0),
                "failure_count": h.get("failure_count", 0),
            }
        models_out = {}
        for m in self.models:
            if m.provider_id == "deterministic_dev":
                continue
            ms = self.health.get_model_snapshot(m.provider_id, m.model_id)
            usage_win = self.rate_limiter.get_usage_window(m.key)
            models_out[m.key] = {
                **ms,
                "priority": m.priority,
                "is_free_tier": m.capabilities.is_free_tier,
                "reasoning_tier": m.capabilities.reasoning_tier,
                "supports_json_schema": m.capabilities.supports_json_schema,
                "supports_tools": m.capabilities.supports_tools,
                **usage_win,
            }
        return {
            "scope": "process_local",
            "policy": {
                "free_only_mode": self.settings.llm_free_only_mode,
                "allow_paid_fallback": self.settings.llm_allow_paid_fallback,
                "allow_cross_provider_fallback": self.settings.llm_allow_cross_provider_fallback,
                "total_attempt_budget": self.settings.llm_total_attempt_budget,
                "workflow_deadline_s": self.settings.llm_workflow_deadline_s,
                "timeouts_s": {
                    "structured_fast": self.settings.llm_timeout_structured_fast_s,
                    "reasoning_medium": self.settings.llm_timeout_reasoning_medium_s,
                    "reasoning_heavy": self.settings.llm_timeout_reasoning_heavy_s,
                },
                "budget_inr_limit": self.settings.llm_budget_inr_limit,
                "budget_spent_inr": self._budget_spent_inr,
            },
            "providers": providers_out,
            "models": models_out,
        }
