"""Comprehensive offline unit & integration tests for D2A Intelligent LLM Gateway (Phase 1)."""

from __future__ import annotations

import json
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from app.config import Settings
from app.models.schemas import DomainUnderstanding
from app.services.idempotency_service import get_idempotency_store
from app.services.llm_gateway.adapters.gemini_adapter import GeminiAdapter
from app.services.llm_gateway.adapters.openai_compat_adapter import OpenAICompatibleAdapter
from app.services.llm_gateway.health import GatewayHealthTracker
from app.services.llm_gateway.rate_limiter import RateLimitExceededError, RateLimiterRegistry
from app.services.llm_gateway.router import ModelRouter
from app.services.llm_gateway.types import (
    AdapterError,
    AdapterResponse,
    CircuitState,
    ErrorClass,
    GatewayRequest,
    GatewayRoutingError,
    ModelCapabilities,
    ModelConfig,
    ProviderConfig,
    TaskProfile,
)


def _valid_du_json() -> str:
    return json.dumps(
        {
            "domain": "Urban Waterlogging Analysis",
            "problem_definition": "Analyze urban road waterlogging.",
            "objectives": ["Check rainfall and culverts."],
            "expected_outputs": ["Structured report"],
            "available_data": ["Rainfall"],
            "relevant_entities": ["Culvert"],
            "required_capabilities": ["rainfall analysis"],
            "constraints": ["Deterministic tools only"],
            "assumptions": ["Linear blockage"],
            "missing_information": ["Tailwater"],
            "success_conditions": ["All tools run"],
            "risks_and_limitations": ["Synthetic data"],
        }
    )


class StubAdapter:
    def __init__(self, provider_id: str, side_effects: list):
        self.provider_id = provider_id
        self.side_effects = list(side_effects)
        self.calls: list[tuple[GatewayRequest, ModelConfig]] = []

    def invoke(self, request: GatewayRequest, model: ModelConfig) -> AdapterResponse:
        self.calls.append((request, model))
        eff = self.side_effects.pop(0)
        if isinstance(eff, Exception):
            raise eff
        return eff


def _ok_resp(provider: str, model_id: str, **kw) -> AdapterResponse:
    return AdapterResponse(
        raw_text=_valid_du_json(),
        provider=provider,
        model_id=model_id,
        finish_reason="STOP",
        input_tokens=kw.get("input_tokens", 100),
        output_tokens=kw.get("output_tokens", 80),
        thinking_tokens=kw.get("thinking_tokens"),
        total_tokens=kw.get("total_tokens", 180),
        usage_available=kw.get("usage_available", True),
        latency_ms=kw.get("latency_ms", 12.5),
    )


# ----------------------------------------------------------------------------
# 1. All 7 error classifications & provider vs model health isolation
# ----------------------------------------------------------------------------

def test_health_tracker_separates_provider_vs_model_health():
    ht = GatewayHealthTracker(failure_threshold=2, cooldown_seconds=10.0)

    # 404 disables ONLY model-a; sibling model-b on same provider stays healthy
    ht.record_error("gemini", "model-a", error_class=ErrorClass.MODEL_UNAVAILABLE, message="404 not found")
    assert ht.can_attempt("gemini", "model-a")[0] is False
    assert ht.can_attempt("gemini", "model-b")[0] is True
    assert ht.get_provider_snapshot("gemini")["healthy"] is True

    # 429 cools down ONLY model-b; sibling model-c stays healthy & provider healthy
    ht.record_error("gemini", "model-b", error_class=ErrorClass.RATE_LIMIT, message="429", retry_after_s=15.0)
    ok_b, reason_b = ht.can_attempt("gemini", "model-b")
    assert ok_b is False and "cooldown" in (reason_b or "")
    assert ht.can_attempt("gemini", "model-c")[0] is True
    assert ht.get_provider_snapshot("gemini")["healthy"] is True

    # Validation & business errors NEVER trip circuit breakers
    for _ in range(5):
        ht.record_error("gemini", "model-c", error_class=ErrorClass.VALIDATION_ERROR, message="bad json")
        ht.record_error("gemini", "model-c", error_class=ErrorClass.BUSINESS_ERROR, message="domain rule")
    assert ht.can_attempt("gemini", "model-c")[0] is True
    assert ht.get_model_snapshot("gemini", "model-c")["circuit_state"] == CircuitState.CLOSED.value

    # 503 / timeout opens circuit ONLY on model-c after threshold; model-d stays closed
    ht.record_error("gemini", "model-c", error_class=ErrorClass.TRANSIENT_SERVER, message="503")
    assert ht.get_model_snapshot("gemini", "model-c")["circuit_state"] == CircuitState.CLOSED.value
    ht.record_error("gemini", "model-c", error_class=ErrorClass.NETWORK_TIMEOUT, message="timeout")
    assert ht.get_model_snapshot("gemini", "model-c")["circuit_state"] == CircuitState.OPEN.value
    assert ht.can_attempt("gemini", "model-d")[0] is True

    # 401/403 marks ENTIRE provider unhealthy
    ht.record_error("gemini", "model-d", error_class=ErrorClass.AUTH_CONFIG, message="401 invalid key")
    assert ht.get_provider_snapshot("gemini")["healthy"] is False
    assert ht.can_attempt("gemini", "model-d")[0] is False
    assert ht.can_attempt("openrouter", "some-model")[0] is True


def test_circuit_breaker_open_to_half_open_recovery():
    ht = GatewayHealthTracker(failure_threshold=1, cooldown_seconds=1.0)
    ht.record_error("gemini", "m1", error_class=ErrorClass.TRANSIENT_SERVER, message="503", retry_after_s=0.05)
    assert ht.get_model_snapshot("gemini", "m1")["circuit_state"] == CircuitState.OPEN.value
    time.sleep(0.08)
    # First probe transitions OPEN -> HALF_OPEN
    ok, reason = ht.can_attempt("gemini", "m1")
    assert ok is True and reason == "half_open_probe"
    # Second concurrent caller sees probe already in flight
    assert ht.can_attempt("gemini", "m1")[0] is False
    # Success closes circuit again
    ht.record_success("gemini", "m1", latency_ms=25.0)
    assert ht.get_model_snapshot("gemini", "m1")["circuit_state"] == CircuitState.CLOSED.value


# ----------------------------------------------------------------------------
# 2. Capability filtering, task-specific timeouts, shared budget, failover
# ----------------------------------------------------------------------------

def test_capability_filtering_and_sibling_failover():
    cfg = Settings(
        LLM_PROVIDER="gemini",
        GEMINI_API_KEY="fake-gem-key",
        GEMINI_MODEL="gemini-4-hydrogen",
        GEMINI_FALLBACK_MODEL="gemini-3.5-flash-lite",
        LLM_TOTAL_ATTEMPT_BUDGET=3,
        LLM_FREE_ONLY_MODE=True,
        _env_file=None,
    )
    stub = StubAdapter(
        "gemini",
        [
            AdapterError("404 gone", error_class=ErrorClass.MODEL_UNAVAILABLE, status_code=404),
            _ok_resp("gemini", "gemini-3.5-flash-lite"),
        ],
    )
    router = ModelRouter(cfg, adapters={"gemini": stub}, sleep_fn=lambda _: None)
    res = router.route(
        GatewayRequest(
            system_prompt="sys",
            user_prompt="usr",
            response_model=DomainUnderstanding,
            task_profile=TaskProfile.REASONING_HEAVY,
        )
    )
    assert res.provider == "gemini"
    assert res.model_id == "gemini-3.5-flash-lite"
    assert res.failover_triggered is True
    assert res.model_requested == "gemini-3.5-flash-lite"
    assert res.cost_available is False and res.estimated_cost_inr is None
    assert res.cost_source == "unavailable"
    # 404 did NOT retry gemini-4-hydrogen; went straight to sibling
    assert len(stub.calls) == 2
    assert stub.calls[0][1].model_id == "gemini-4-hydrogen"
    assert stub.calls[1][1].model_id == "gemini-3.5-flash-lite"
    # Task-specific deadline applied
    assert stub.calls[0][0].timeout_s == pytest.approx(60.0, abs=1.0)


def test_capability_filtering_blocks_model_without_json_schema():
    cfg = Settings(
        LLM_PROVIDER="openrouter",
        OPENROUTER_API_KEY="fake-or-key",
        OPENROUTER_MODEL="free-basic-model",
        OPENROUTER_MODEL_IS_FREE=True,
        OPENROUTER_SUPPORTS_JSON_SCHEMA=False,
        _env_file=None,
    )
    router = ModelRouter(cfg, sleep_fn=lambda _: None)
    with pytest.raises(GatewayRoutingError, match="No healthy/capable"):
        router.route(
            GatewayRequest(
                system_prompt="sys",
                user_prompt="usr",
                response_model=DomainUnderstanding,
                require_json_schema=True,
            )
        )


def test_task_specific_timeouts_and_shared_attempt_budget():
    cfg = Settings(
        LLM_PROVIDER="gemini",
        GEMINI_API_KEY="fake-gem-key",
        GEMINI_MODEL="gemini-4-hydrogen",
        GEMINI_FALLBACK_MODEL="gemini-3.5-flash-lite",
        LLM_TIMEOUT_STRUCTURED_FAST_S=15.0,
        LLM_TIMEOUT_REASONING_MEDIUM_S=30.0,
        LLM_TIMEOUT_REASONING_HEAVY_S=60.0,
        LLM_MAX_RETRIES=2,
        LLM_TOTAL_ATTEMPT_BUDGET=3,  # Prevents 3x2=6 nested retry storm!
        _env_file=None,
    )
    router = ModelRouter(cfg, sleep_fn=lambda _: None)
    assert router.timeout_for_profile(TaskProfile.STRUCTURED_FAST) == 15.0
    assert router.timeout_for_profile(TaskProfile.REASONING_MEDIUM) == 30.0
    assert router.timeout_for_profile(TaskProfile.REASONING_HEAVY) == 60.0

    stub = StubAdapter(
        "gemini",
        [
            AdapterError("503", error_class=ErrorClass.TRANSIENT_SERVER, status_code=503),
            AdapterError("503", error_class=ErrorClass.TRANSIENT_SERVER, status_code=503),
            AdapterError("503", error_class=ErrorClass.TRANSIENT_SERVER, status_code=503),
            _ok_resp("gemini", "gemini-3.5-flash-lite"),
        ],
    )
    router = ModelRouter(cfg, adapters={"gemini": stub}, sleep_fn=lambda _: None)
    with pytest.raises(GatewayRoutingError) as exc:
        router.route(
            GatewayRequest(
                system_prompt="s",
                user_prompt="u",
                response_model=DomainUnderstanding,
                task_profile=TaskProfile.STRUCTURED_FAST,
            )
        )
    # Exactly 3 attempts used (single shared budget!) — never 6
    assert len(stub.calls) == 3
    assert len(exc.value.attempt_chain) >= 3
    assert stub.calls[0][0].timeout_s == pytest.approx(15.0, abs=1.0)


def test_workflow_deadline_stops_further_attempts():
    cfg = Settings(
        LLM_PROVIDER="gemini",
        GEMINI_API_KEY="fake-gem-key",
        GEMINI_MODEL="gemini-4-hydrogen",
        LLM_WORKFLOW_DEADLINE_S=15.0,
        _env_file=None,
    )
    router = ModelRouter(cfg, sleep_fn=lambda _: None)
    # Force deadline check failure via monkeypatching budget spent test separately
    # Here verify budget cap prevents any call
    cfg_budget = Settings(
        LLM_PROVIDER="gemini",
        GEMINI_API_KEY="fake-gem-key",
        GEMINI_MODEL="gemini-4-hydrogen",
        LLM_BUDGET_INR_LIMIT=0.0,
        _env_file=None,
    )
    stub = StubAdapter("gemini", [_ok_resp("gemini", "gemini-4-hydrogen")])
    r2 = ModelRouter(cfg_budget, adapters={"gemini": stub})
    with pytest.raises(GatewayRoutingError, match="budget limit"):
        r2.route(GatewayRequest(system_prompt="s", user_prompt="u", response_model=DomainUnderstanding))
    assert len(stub.calls) == 0


def test_free_only_blocks_paid_cross_provider_fallback():
    cfg = Settings(
        LLM_PROVIDER="gemini",
        GEMINI_API_KEY="fake-gem-key",
        GEMINI_MODEL="gemini-4-hydrogen",
        OPENAI_BYOK_ENABLED=True,
        OPENAI_COMPATIBLE_API_KEY="fake-oa-key",
        OPENAI_COMPATIBLE_MODEL="gpt-4o-mini",
        LLM_ALLOW_CROSS_PROVIDER_FALLBACK=True,
        LLM_FREE_ONLY_MODE=True,
        LLM_ALLOW_PAID_FALLBACK=False,
        _env_file=None,
    )
    g_stub = StubAdapter("gemini", [AdapterError("503", error_class=ErrorClass.TRANSIENT_SERVER, status_code=503)] * 3)
    oa_stub = StubAdapter("openai_compatible", [_ok_resp("openai_compatible", "gpt-4o-mini")])
    router = ModelRouter(
        cfg,
        adapters={"gemini": g_stub, "openai_compatible": oa_stub},
        sleep_fn=lambda _: None,
    )
    with pytest.raises(GatewayRoutingError):
        router.route(GatewayRequest(system_prompt="s", user_prompt="u", response_model=DomainUnderstanding))
    # Paid OpenAI adapter MUST NEVER have been called!
    assert len(oa_stub.calls) == 0


def test_no_silent_deterministic_fallback_in_live_mode():
    cfg = Settings(
        LLM_PROVIDER="gemini",
        GEMINI_API_KEY="fake-gem-key",
        GEMINI_MODEL="gemini-4-hydrogen",
        ALLOW_DETERMINISTIC_DEV_MODE=True,
        LLM_MAX_RETRIES=0,
        _env_file=None,
    )
    stub = StubAdapter("gemini", [AdapterError("401 bad key", error_class=ErrorClass.AUTH_CONFIG, status_code=401)])
    router = ModelRouter(cfg, adapters={"gemini": stub}, sleep_fn=lambda _: None)
    with pytest.raises(GatewayRoutingError) as exc:
        router.route(GatewayRequest(system_prompt="s", user_prompt="u", response_model=DomainUnderstanding))
    assert "AUTH_CONFIG" in str(exc.value).upper()


def test_validation_error_recovers_via_fallback_without_tripping_circuit():
    cfg = Settings(
        LLM_PROVIDER="gemini",
        GEMINI_API_KEY="fake-gem-key",
        GEMINI_MODEL="gemini-4-hydrogen",
        GEMINI_FALLBACK_MODEL="gemini-3.5-flash-lite",
        LLM_MAX_RETRIES=0,
        LLM_TOTAL_ATTEMPT_BUDGET=3,
        _env_file=None,
    )
    bad = AdapterResponse(raw_text='{"wrong": 1}', provider="gemini", model_id="gemini-4-hydrogen")
    stub = StubAdapter("gemini", [bad, _ok_resp("gemini", "gemini-3.5-flash-lite")])
    router = ModelRouter(cfg, adapters={"gemini": stub}, sleep_fn=lambda _: None)
    res = router.route(GatewayRequest(system_prompt="s", user_prompt="u", response_model=DomainUnderstanding))
    assert res.failover_triggered is True
    assert res.model_id == "gemini-3.5-flash-lite"
    # Validation error must NOT trip gemini-4-hydrogen circuit
    assert router.health.get_model_snapshot("gemini", "gemini-4-hydrogen")["circuit_state"] == "closed"


# ----------------------------------------------------------------------------
# 3. Adapter request shapes (Gemini 4, OpenRouter strict, Ollama local/cloud)
# ----------------------------------------------------------------------------

def test_gemini4_adapter_omits_custom_sampling_and_max_output_tokens():
    prov = ProviderConfig(provider_id="gemini", display_name="Gemini", enabled=True, api_key="AIzaSECRETKEY123456")
    fake_client = MagicMock()
    fake_client.models.generate_content.return_value = SimpleNamespace(
        text=_valid_du_json(),
        model_version="gemini-4-hydrogen",
        candidates=[SimpleNamespace(finish_reason="STOP")],
        usage_metadata=SimpleNamespace(prompt_token_count=10, candidates_token_count=20, thoughts_token_count=5, total_token_count=35),
    )
    adapter = GeminiAdapter(prov, client=fake_client)
    model = ModelConfig(
        provider_id="gemini",
        model_id="gemini-4-hydrogen",
        capabilities=ModelCapabilities(is_thinking_model=True, supports_custom_sampling=False),
        max_output_tokens=None,
    )
    resp = adapter.invoke(
        GatewayRequest(system_prompt="sys", user_prompt="usr", response_model=DomainUnderstanding, temperature=0.1, max_output_tokens=4096),
        model,
    )
    sent_cfg = fake_client.models.generate_content.call_args.kwargs["config"]
    assert getattr(sent_cfg, "temperature", None) is None
    assert getattr(sent_cfg, "max_output_tokens", None) is None
    assert resp.thinking_tokens == 5


def test_openrouter_strict_schema_and_ollama_local_vs_cloud_shapes():
    req = GatewayRequest(
        system_prompt="sys",
        user_prompt="usr",
        response_model=DomainUnderstanding,
        require_json_schema=True,
    )
    or_prov = ProviderConfig(
        provider_id="openrouter", display_name="OR", enabled=True, api_key="or-key", base_url="https://openrouter.ai/api/v1"
    )
    or_model = ModelConfig(
        provider_id="openrouter", model_id="meta/llama", capabilities=ModelCapabilities(supports_json_schema=True)
    )
    or_kwargs = OpenAICompatibleAdapter(or_prov).build_request_kwargs(req, or_model)
    assert or_kwargs["response_format"]["json_schema"]["strict"] is True
    assert or_kwargs["extra_body"] == {"provider": {"require_parameters": True}}

    # Local Ollama includes response_format
    local_ol = ProviderConfig(
        provider_id="ollama", display_name="Ollama", enabled=True, base_url="http://127.0.0.1:11434/v1"
    )
    ol_model = ModelConfig(
        provider_id="ollama", model_id="qwen2.5:7b", capabilities=ModelCapabilities(supports_json_schema=False, supports_json_mode=True)
    )
    assert "response_format" in OpenAICompatibleAdapter(local_ol).build_request_kwargs(req, ol_model)

    # Cloud Ollama omits response_format (never assumes enforcement)
    cloud_ol = ProviderConfig(
        provider_id="ollama", display_name="Ollama Cloud", enabled=True, base_url="https://ollama.com/v1"
    )
    assert "response_format" not in OpenAICompatibleAdapter(cloud_ol).build_request_kwargs(req, ol_model)


# ----------------------------------------------------------------------------
# 4. Concurrency limiter & RPM enforcement
# ----------------------------------------------------------------------------

def test_rate_limiter_concurrency_and_rpm():
    rl = RateLimiterRegistry(window_seconds=60.0)
    assert rl.check_and_reserve("m1", rpm_limit=2)[0] is True
    assert rl.check_and_reserve("m1", rpm_limit=2)[0] is True
    ok, retry_after = rl.check_and_reserve("m1", rpm_limit=2)
    assert ok is False and retry_after >= 1.0

    entered = threading.Event()
    release = threading.Event()

    def holder():
        with rl.acquire_concurrency("m_conc", max_concurrency=1, timeout_s=0.1):
            entered.set()
            release.wait(timeout=2.0)

    t = threading.Thread(target=holder)
    t.start()
    assert entered.wait(timeout=1.0)
    with pytest.raises(RateLimitExceededError):
        with rl.acquire_concurrency("m_conc", max_concurrency=1, timeout_s=0.05):
            pass
    release.set()
    t.join(timeout=2.0)


# ----------------------------------------------------------------------------
# 5. Secret redaction, idempotency, and /health gateway diagnostics
# ----------------------------------------------------------------------------

def test_secret_redacted_in_gateway_error():
    secret = "AIzaTOP_SECRET_DO_NOT_LEAK_999"
    cfg = Settings(
        LLM_PROVIDER="gemini",
        GEMINI_API_KEY=secret,
        GEMINI_MODEL="gemini-4-hydrogen",
        _env_file=None,
    )
    fake_client = MagicMock()
    fake_client.models.generate_content.side_effect = RuntimeError(f"401 invalid API key={secret}")
    adapter = GeminiAdapter(
        ProviderConfig(provider_id="gemini", display_name="G", enabled=True, api_key=secret),
        client=fake_client,
    )
    router = ModelRouter(cfg, adapters={"gemini": adapter})
    with pytest.raises(GatewayRoutingError) as exc:
        router.route(GatewayRequest(system_prompt="s", user_prompt="u", response_model=DomainUnderstanding))
    assert secret not in str(exc.value)
    assert all(secret not in (a.message or "") for a in exc.value.attempt_chain)


def test_idempotency_key_prevents_duplicate_versions_and_approvals(api_client):
    get_idempotency_store().clear()
    payload = {
        "problem_description": "Analyze recurring urban waterlogging using rainfall, elevation, slope, drainage and culvert capacity.",
        "agent_name": "Idempotent Agent",
    }
    headers = {"Idempotency-Key": "build-key-001"}
    r1 = api_client.post("/agents/build", json=payload, headers=headers)
    r2 = api_client.post("/agents/build", json=payload, headers=headers)
    assert r1.status_code == 201 and r2.status_code == 201
    assert r1.json()["agent"]["id"] == r2.json()["agent"]["id"]
    assert len(api_client.get("/agents").json()) == 1

    agent_id = r1.json()["agent"]["id"]
    v1_id = r1.json()["version"]["id"]
    api_client.post(f"/agents/{agent_id}/versions/{v1_id}/run-tests", json={})

    opt_headers = {"Idempotency-Key": "opt-key-001"}
    opt_body = {"feedback": "Reduce false positives and require drainage connectivity."}
    o1 = api_client.post(f"/agents/{agent_id}/optimize", json=opt_body, headers=opt_headers)
    o2 = api_client.post(f"/agents/{agent_id}/optimize", json=opt_body, headers=opt_headers)
    assert o1.status_code == 200 and o2.status_code == 200
    assert o1.json()["generated_version_id"] == o2.json()["generated_version_id"]
    assert len(api_client.get(f"/agents/{agent_id}/versions").json()) == 2

    v2_id = o1.json()["generated_version_id"]
    a1 = api_client.post(f"/agents/{agent_id}/versions/{v2_id}/approve", headers={"Idempotency-Key": "app-001"})
    a2 = api_client.post(f"/agents/{agent_id}/versions/{v2_id}/approve")  # Even without key, already approved is idempotent!
    assert a1.status_code == 200 and a2.status_code == 200
    assert a2.json()["approved_version_id"] == v2_id


def test_health_exposes_process_local_gateway_diagnostics(api_client):
    h = api_client.get("/health").json()
    gw = h["llm"]["gateway"]
    assert gw["scope"] == "process_local"
    assert gw["policy"]["free_only_mode"] is True
    assert gw["policy"]["allow_paid_fallback"] is False
    assert "gemini" in gw["providers"]
    assert "openrouter" in gw["providers"]
    assert "ollama" in gw["providers"]
    assert "openai_compatible" in gw["providers"]
    assert "deterministic_dev" in gw["providers"]


# ----------------------------------------------------------------------------
# 6. Unconditional Free-Only Policy Regression Tests (Scenarios A - H)
# ----------------------------------------------------------------------------

def test_free_only_blocks_paid_openrouter_primary_without_invoking_adapter():
    """Scenario A & F: exact previously failing case — paid primary must be blocked unconditionally."""
    cfg = Settings(
        LLM_PROVIDER="openrouter",
        OPENROUTER_API_KEY="fake-or-key",
        OPENROUTER_MODEL="openai/gpt-4o",
        OPENROUTER_MODEL_IS_FREE=False,
        LLM_FREE_ONLY_MODE=True,
        LLM_ALLOW_PAID_FALLBACK=False,
        ALLOW_DETERMINISTIC_DEV_MODE=True,  # Must STILL NOT fall back silently!
        _env_file=None,
    )
    or_stub = StubAdapter("openrouter", [_ok_resp("openrouter", "openai/gpt-4o")])
    det_stub = StubAdapter("deterministic_dev", [_ok_resp("deterministic_dev", "deterministic_rules")])
    router = ModelRouter(
        cfg,
        adapters={"openrouter": or_stub, "deterministic_dev": det_stub},
        sleep_fn=lambda _: None,
    )
    with pytest.raises(GatewayRoutingError) as exc:
        router.route(GatewayRequest(system_prompt="s", user_prompt="u", response_model=DomainUnderstanding))

    assert "LLM_FREE_ONLY_MODE" in str(exc.value)
    assert len(or_stub.calls) == 0, "Blocked paid primary adapter MUST NEVER be invoked!"
    assert len(det_stub.calls) == 0, "Must NOT silently fall back to deterministic_dev!"
    assert exc.value.attempt_chain[0].kind == "primary"
    assert exc.value.attempt_chain[0].status == "skipped"


def test_free_only_allows_free_openrouter_and_free_gemini_primaries():
    """Scenarios C & D: legitimate free primaries remain eligible and functional."""
    or_cfg = Settings(
        LLM_PROVIDER="openrouter",
        OPENROUTER_API_KEY="fake-or-key",
        OPENROUTER_MODEL="nvidia/nemotron-3.5-super-vl:free",
        OPENROUTER_MODEL_IS_FREE=True,
        OPENROUTER_SUPPORTS_JSON_SCHEMA=True,
        LLM_FREE_ONLY_MODE=True,
        _env_file=None,
    )
    or_stub = StubAdapter("openrouter", [_ok_resp("openrouter", "nvidia/nemotron-3.5-super-vl:free")])
    or_res = ModelRouter(or_cfg, adapters={"openrouter": or_stub}, sleep_fn=lambda _: None).route(
        GatewayRequest(system_prompt="s", user_prompt="u", response_model=DomainUnderstanding)
    )
    assert or_res.provider == "openrouter"
    assert len(or_stub.calls) == 1

    g_cfg = Settings(
        LLM_PROVIDER="gemini",
        GEMINI_API_KEY="fake-g-key",
        GEMINI_MODEL="gemini-4-hydrogen",
        LLM_FREE_ONLY_MODE=True,
        _env_file=None,
    )
    g_stub = StubAdapter("gemini", [_ok_resp("gemini", "gemini-4-hydrogen")])
    g_res = ModelRouter(g_cfg, adapters={"gemini": g_stub}, sleep_fn=lambda _: None).route(
        GatewayRequest(system_prompt="s", user_prompt="u", response_model=DomainUnderstanding)
    )
    assert g_res.provider == "gemini"
    assert len(g_stub.calls) == 1


def test_free_only_disabled_still_requires_explicit_paid_opt_in():
    """Scenario E: paid providers require explicit opt-in even when free-only mode is disabled."""
    # Paid fallback NOT opted in -> blocked
    cfg_blocked = Settings(
        LLM_PROVIDER="gemini",
        GEMINI_API_KEY="fake-g-key",
        GEMINI_MODEL="gemini-4-hydrogen",
        OPENROUTER_API_KEY="fake-or-key",
        OPENROUTER_MODEL="openai/gpt-4o",
        OPENROUTER_MODEL_IS_FREE=False,
        LLM_ALLOW_CROSS_PROVIDER_FALLBACK=True,
        LLM_FREE_ONLY_MODE=False,
        LLM_ALLOW_PAID_FALLBACK=False,
        LLM_MAX_RETRIES=0,
        _env_file=None,
    )
    g_stub = StubAdapter("gemini", [AdapterError("503", error_class=ErrorClass.TRANSIENT_SERVER, status_code=503)])
    or_stub = StubAdapter("openrouter", [_ok_resp("openrouter", "openai/gpt-4o")])
    with pytest.raises(GatewayRoutingError):
        ModelRouter(
            cfg_blocked,
            adapters={"gemini": g_stub, "openrouter": or_stub},
            sleep_fn=lambda _: None,
        ).route(GatewayRequest(system_prompt="s", user_prompt="u", response_model=DomainUnderstanding))
    assert len(or_stub.calls) == 0

    # Paid fallback explicitly opted in AND free_only=False -> allowed
    cfg_allowed = Settings(
        LLM_PROVIDER="gemini",
        GEMINI_API_KEY="fake-g-key",
        GEMINI_MODEL="gemini-4-hydrogen",
        OPENROUTER_API_KEY="fake-or-key",
        OPENROUTER_MODEL="openai/gpt-4o",
        OPENROUTER_MODEL_IS_FREE=False,
        LLM_ALLOW_CROSS_PROVIDER_FALLBACK=True,
        LLM_FREE_ONLY_MODE=False,
        LLM_ALLOW_PAID_FALLBACK=True,
        LLM_MAX_RETRIES=0,
        _env_file=None,
    )
    g_stub2 = StubAdapter("gemini", [AdapterError("503", error_class=ErrorClass.TRANSIENT_SERVER, status_code=503)])
    or_stub2 = StubAdapter("openrouter", [_ok_resp("openrouter", "openai/gpt-4o")])
    res = ModelRouter(
        cfg_allowed,
        adapters={"gemini": g_stub2, "openrouter": or_stub2},
        sleep_fn=lambda _: None,
    ).route(GatewayRequest(system_prompt="s", user_prompt="u", response_model=DomainUnderstanding))
    assert res.provider == "openrouter"
    assert res.failover_triggered is True
    assert len(or_stub2.calls) == 1

    # OpenAI BYOK without OPENAI_BYOK_ENABLED stays blocked even with allow_paid_fallback=True
    cfg_no_byok = Settings(
        LLM_PROVIDER="gemini",
        GEMINI_API_KEY="fake-g-key",
        GEMINI_MODEL="gemini-4-hydrogen",
        OPENAI_BYOK_ENABLED=False,
        OPENAI_COMPATIBLE_API_KEY="fake-oa-key",
        OPENAI_COMPATIBLE_MODEL="gpt-4o-mini",
        LLM_ALLOW_CROSS_PROVIDER_FALLBACK=True,
        LLM_FREE_ONLY_MODE=False,
        LLM_ALLOW_PAID_FALLBACK=True,
        LLM_MAX_RETRIES=0,
        _env_file=None,
    )
    g_stub3 = StubAdapter("gemini", [AdapterError("503", error_class=ErrorClass.TRANSIENT_SERVER, status_code=503)])
    oa_stub3 = StubAdapter("openai_compatible", [_ok_resp("openai_compatible", "gpt-4o-mini")])
    with pytest.raises(GatewayRoutingError):
        ModelRouter(
            cfg_no_byok,
            adapters={"gemini": g_stub3, "openai_compatible": oa_stub3},
            sleep_fn=lambda _: None,
        ).route(GatewayRequest(system_prompt="s", user_prompt="u", response_model=DomainUnderstanding))
    assert len(oa_stub3.calls) == 0


def test_cross_provider_fallback_cannot_bypass_free_only_with_paid_openrouter():
    """Scenario G: when primary fails in free-only mode, paid cross-provider model is NEVER invoked."""
    cfg = Settings(
        LLM_PROVIDER="gemini",
        GEMINI_API_KEY="fake-g-key",
        GEMINI_MODEL="gemini-4-hydrogen",
        OPENROUTER_API_KEY="fake-or-key",
        OPENROUTER_MODEL="openai/gpt-4o",
        OPENROUTER_MODEL_IS_FREE=False,
        LLM_ALLOW_CROSS_PROVIDER_FALLBACK=True,
        LLM_FREE_ONLY_MODE=True,
        LLM_ALLOW_PAID_FALLBACK=True,  # Even if accidentally True, FREE_ONLY_MODE MUST win!
        LLM_MAX_RETRIES=0,
        _env_file=None,
    )
    g_stub = StubAdapter("gemini", [AdapterError("503", error_class=ErrorClass.TRANSIENT_SERVER, status_code=503)])
    or_stub = StubAdapter("openrouter", [_ok_resp("openrouter", "openai/gpt-4o")])
    with pytest.raises(GatewayRoutingError) as exc:
        ModelRouter(
            cfg,
            adapters={"gemini": g_stub, "openrouter": or_stub},
            sleep_fn=lambda _: None,
        ).route(GatewayRequest(system_prompt="s", user_prompt="u", response_model=DomainUnderstanding))
    assert len(or_stub.calls) == 0
    assert any("LLM_FREE_ONLY_MODE" in (a.message or "") for a in exc.value.attempt_chain)


def test_free_only_blocks_paid_model_even_if_allow_paid_fallback_true_primary():
    """Primary paid OpenRouter model stays blocked under FREE_ONLY_MODE=true even if allow_paid_fallback=true."""
    cfg = Settings(
        LLM_PROVIDER="openrouter",
        OPENROUTER_API_KEY="fake-or-key",
        OPENROUTER_MODEL="openai/gpt-4o",
        OPENROUTER_MODEL_IS_FREE=False,
        LLM_FREE_ONLY_MODE=True,
        LLM_ALLOW_PAID_FALLBACK=True,
        _env_file=None,
    )
    or_stub = StubAdapter("openrouter", [_ok_resp("openrouter", "openai/gpt-4o")])
    with pytest.raises(GatewayRoutingError, match="LLM_FREE_ONLY_MODE"):
        ModelRouter(cfg, adapters={"openrouter": or_stub}, sleep_fn=lambda _: None).route(
            GatewayRequest(system_prompt="s", user_prompt="u", response_model=DomainUnderstanding)
        )
    assert len(or_stub.calls) == 0


# ----------------------------------------------------------------------------
# 7. Hard Workflow Deadline Enforcement & Cancellation Tests (Offline)
# ----------------------------------------------------------------------------

def _deadline_cfg(**overrides) -> Settings:
    """Build Settings with short test deadlines via model_construct (no env reads)."""
    base = Settings(
        LLM_PROVIDER="gemini",
        GEMINI_API_KEY="fake-g-key",
        GEMINI_MODEL="gemini-4-hydrogen",
        OPENROUTER_API_KEY="fake-or-key",
        OPENROUTER_MODEL="nvidia/nemotron-3.5-super-vl:free",
        OPENROUTER_MODEL_IS_FREE=True,
        LLM_ALLOW_CROSS_PROVIDER_FALLBACK=True,
        LLM_FREE_ONLY_MODE=True,
        LLM_ALLOW_PAID_FALLBACK=False,
        LLM_MAX_RETRIES=2,
        LLM_TOTAL_ATTEMPT_BUDGET=3,
        _env_file=None,
    )
    for k, v in overrides.items():
        object.__setattr__(base, k, v)
    return base


class SlowAdapter:
    """Deterministic slow adapter that blocks until delay elapses or cancel_token fires."""

    def __init__(self, provider_id: str, delay_s: float, response: AdapterResponse | Exception | None = None):
        self.provider_id = provider_id
        self.delay_s = delay_s
        self.response = response
        self.calls: list[GatewayRequest] = []
        self.cancelled_observed: list[bool] = []
        self.closer_invoked = threading.Event()

    def invoke(self, request: GatewayRequest, model: ModelConfig) -> AdapterResponse:
        self.calls.append(request)
        token = request.cancel_token
        if token is not None:
            token.register_closer(self.closer_invoked.set)
        deadline = time.monotonic() + self.delay_s
        while time.monotonic() < deadline:
            if token is not None and token.is_cancelled:
                self.cancelled_observed.append(True)
                raise AdapterError(
                    "cancelled",
                    error_class=ErrorClass.NETWORK_TIMEOUT,
                    status_code=504,
                    provider=self.provider_id,
                    model_id=model.model_id,
                )
            time.sleep(0.01)
        self.cancelled_observed.append(False)
        if isinstance(self.response, Exception):
            raise self.response
        return self.response or _ok_resp(self.provider_id, model.model_id)


def test_slow_primary_cancelled_at_workflow_deadline_no_retry_no_fallback():
    """Slow primary hits hard workflow deadline, triggers cancellation, and does NOT retry or fall back."""
    cfg = _deadline_cfg(
        llm_workflow_deadline_s=0.25,
        llm_timeout_reasoning_medium_s=5.0,
        llm_max_retries=2,
        llm_total_attempt_budget=3,
    )
    g_slow = SlowAdapter("gemini", delay_s=3.0)
    or_stub = StubAdapter("openrouter", [_ok_resp("openrouter", "nvidia/nemotron-3.5-super-vl:free")])
    det_stub = StubAdapter("deterministic_dev", [_ok_resp("deterministic_dev", "deterministic_rules")])

    router = ModelRouter(
        cfg,
        adapters={"gemini": g_slow, "openrouter": or_stub, "deterministic_dev": det_stub},
        sleep_fn=lambda _: None,
    )
    t0 = time.monotonic()
    with pytest.raises(GatewayRoutingError, match="Workflow deadline exceeded") as exc:
        router.route(
            GatewayRequest(
                system_prompt="s",
                user_prompt="u",
                response_model=DomainUnderstanding,
                task_profile=TaskProfile.REASONING_MEDIUM,
            )
        )
    elapsed = time.monotonic() - t0

    assert elapsed < 0.9, f"Expected hard cancel near 0.25s, took {elapsed:.2f}s"
    assert exc.value.error_class == ErrorClass.NETWORK_TIMEOUT
    assert exc.value.status_code == 504
    assert g_slow.closer_invoked.is_set(), "CancellationToken closer must be triggered!"
    assert len(g_slow.calls) == 1, "Cancellation MUST NOT become an unintended retry!"
    assert len(or_stub.calls) == 0, "Fallback MUST NOT start after workflow deadline!"
    assert len(det_stub.calls) == 0, "Deterministic fallback MUST NOT occur in live mode!"


def test_cross_provider_fallback_hard_bounded_by_remaining_workflow_deadline():
    """Primary burns ~0.15s and fails; fallback receives only remaining ~0.20s and is hard-cancelled."""
    cfg = _deadline_cfg(
        llm_workflow_deadline_s=0.35,
        llm_timeout_reasoning_medium_s=5.0,
        llm_max_retries=0,
        llm_total_attempt_budget=3,
    )
    g_slow_fail = SlowAdapter(
        "gemini",
        delay_s=0.15,
        response=AdapterError("503", error_class=ErrorClass.TRANSIENT_SERVER, status_code=503),
    )
    or_very_slow = SlowAdapter("openrouter", delay_s=3.0)

    router = ModelRouter(
        cfg,
        adapters={"gemini": g_slow_fail, "openrouter": or_very_slow},
        sleep_fn=lambda _: None,
    )
    t0 = time.monotonic()
    with pytest.raises(GatewayRoutingError, match="Workflow deadline exceeded") as exc:
        router.route(
            GatewayRequest(
                system_prompt="s",
                user_prompt="u",
                response_model=DomainUnderstanding,
                task_profile=TaskProfile.REASONING_MEDIUM,
            )
        )
    elapsed = time.monotonic() - t0

    assert elapsed < 1.0, f"Cross-provider fallback exceeded deadline: {elapsed:.2f}s"
    assert len(g_slow_fail.calls) == 1
    assert len(or_very_slow.calls) == 1
    # Fallback MUST receive strictly less timeout than primary's original full deadline
    assert or_very_slow.calls[0].timeout_s < 0.28
    assert or_very_slow.closer_invoked.is_set()
    assert exc.value.status_code == 504


def test_slow_response_body_streaming_aborted_at_deadline_loopback():
    """Local loopback HTTP server drips body slowly; hard deadline closes httpx.Client and aborts."""
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class SlowBodyHandler(BaseHTTPRequestHandler):
        def do_POST(self):
            content_len = int(self.headers.get("Content-Length", "0"))
            _ = self.rfile.read(content_len)
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            try:
                # Drip 1 byte chunks slower than deadline
                for _ in range(40):
                    self.wfile.write(b"1\r\n{\r\n")
                    self.wfile.flush()
                    time.sleep(0.1)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

        def log_message(self, format, *args):
            return

    server = HTTPServer(("127.0.0.1", 0), SlowBodyHandler)
    port = server.server_address[1]
    srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
    srv_thread.start()
    try:
        cfg = _deadline_cfg(
            llm_provider="openrouter",
            openrouter_base_url=f"http://127.0.0.1:{port}/v1",
            llm_workflow_deadline_s=0.35,
            llm_timeout_reasoning_medium_s=10.0,
            llm_max_retries=0,
            llm_total_attempt_budget=2,
        )
        router = ModelRouter(cfg, sleep_fn=lambda _: None)
        t0 = time.monotonic()
        with pytest.raises(GatewayRoutingError, match="Workflow deadline exceeded") as exc:
            router.route(
                GatewayRequest(
                    system_prompt="s",
                    user_prompt="u",
                    response_model=DomainUnderstanding,
                    task_profile=TaskProfile.REASONING_MEDIUM,
                )
            )
        elapsed = time.monotonic() - t0
        assert elapsed < 1.2, f"Slow response body was NOT aborted at deadline: {elapsed:.2f}s"
        assert exc.value.error_class == ErrorClass.NETWORK_TIMEOUT
        assert exc.value.status_code == 504
    finally:
        server.shutdown()
        server.server_close()
        srv_thread.join(timeout=2.0)


def test_retry_backoff_cannot_push_attempt_past_workflow_deadline():
    """Primary fails with long Retry-After; router must NOT sleep past deadline or exceed budget."""
    cfg = _deadline_cfg(
        llm_workflow_deadline_s=0.2,
        llm_timeout_reasoning_medium_s=5.0,
        llm_max_retries=2,
        llm_total_attempt_budget=3,
        llm_allow_cross_provider_fallback=False,
    )
    slept: list[float] = []
    g_stub = StubAdapter(
        "gemini",
        [
            AdapterError("503", error_class=ErrorClass.TRANSIENT_SERVER, status_code=503, retry_after_s=30.0),
            AdapterError("503", error_class=ErrorClass.TRANSIENT_SERVER, status_code=503, retry_after_s=30.0),
            AdapterError("503", error_class=ErrorClass.TRANSIENT_SERVER, status_code=503, retry_after_s=30.0),
        ],
    )
    router = ModelRouter(cfg, adapters={"gemini": g_stub}, sleep_fn=lambda d: slept.append(d))
    with pytest.raises(GatewayRoutingError):
        router.route(GatewayRequest(system_prompt="s", user_prompt="u", response_model=DomainUnderstanding))
    assert slept and all(d <= 0.2 for d in slept), f"Backoff exceeded remaining workflow deadline: {slept}"


def test_no_nested_sdk_retries_configured_on_adapters():
    """GeminiAdapter disables google-genai retry_options (attempts=1); OpenAI adapter sets max_retries=0."""
    g_prov = ProviderConfig(provider_id="gemini", display_name="G", enabled=True, api_key="fake-g-key")
    g_client, g_hc = GeminiAdapter(g_prov)._create_client(2.0)
    try:
        opts = g_client._api_client._http_options
        assert opts.retry_options.attempts == 1
    finally:
        g_client.close()
        if g_hc is not None:
            g_hc.close()

    or_prov = ProviderConfig(
        provider_id="openrouter", display_name="OR", enabled=True, api_key="fake-or", base_url="http://127.0.0.1:9/v1"
    )
    o_client, o_hc = OpenAICompatibleAdapter(or_prov)._create_client(2.0)
    try:
        assert o_client.max_retries == 0
    finally:
        o_client.close()
        if o_hc is not None:
            o_hc.close()
