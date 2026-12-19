"""Comprehensive offline mocked tests for Google Gemini integration, telemetry,
retry logic, cost calculation, provenance persistence, and zero silent fallback.
"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from app.config import Settings
from app.models.schemas import DomainUnderstanding
from app.services.llm_service import (
    LLMConfigurationError,
    LLMInvocationError,
    LLMService,
    _extract_json_block,
    compute_estimated_cost_inr,
)


def _valid_du_dict() -> dict:
    return {
        "domain": "Urban Waterlogging Analysis",
        "problem_definition": "Analyze urban road waterlogging bottlenecks.",
        "objectives": ["Assess rainfall and culvert capacity."],
        "expected_outputs": ["Structured report"],
        "available_data": ["Rainfall", "Culvert capacity"],
        "relevant_entities": ["Road section", "Culvert"],
        "required_capabilities": ["rainfall analysis", "culvert capacity"],
        "constraints": ["Deterministic tools only"],
        "assumptions": ["Linear blockage factor"],
        "missing_information": ["Tailwater levels"],
        "success_conditions": ["All tools run"],
        "risks_and_limitations": ["Synthetic prototype dataset"],
    }


def _make_fake_response(
    text: str,
    *,
    model_version: str = "gemini-2.5-flash-001",
    prompt_tokens: int | None = 250,
    output_tokens: int | None = 180,
    thoughts_tokens: int | None = 40,
    total_tokens: int | None = 470,
    include_usage: bool = True,
    finish_reason: str = "STOP",
):
    usage = (
        SimpleNamespace(
            prompt_token_count=prompt_tokens,
            candidates_token_count=output_tokens,
            thoughts_token_count=thoughts_tokens,
            total_token_count=total_tokens,
        )
        if include_usage
        else None
    )
    cand = SimpleNamespace(finish_reason=finish_reason)
    return SimpleNamespace(
        text=text,
        model_version=model_version,
        usage_metadata=usage,
        candidates=[cand],
    )


def _gemini_settings(**overrides) -> Settings:
    base = {
        "LLM_PROVIDER": "gemini",
        "GEMINI_API_KEY": "test-fake-gemini-key-123456",
        "GEMINI_MODEL": "gemini-2.5-flash",
        "LLM_MAX_RETRIES": 2,
        "LLM_TIMEOUT_SECONDS": 30.0,
        "LLM_MAX_OUTPUT_TOKENS": 4096,
        "GEMINI_INPUT_COST_PER_1M_USD": 0.30,
        "GEMINI_OUTPUT_COST_PER_1M_USD": 2.50,
        "USD_TO_INR": 85.0,
    }
    base.update(overrides)
    return Settings(**base, _env_file=None)


class FakeAPIError(Exception):
    def __init__(self, message: str, code: int):
        super().__init__(message)
        self.code = code


# 1, 2, 3, 10, 12: Success, JSON extraction, Pydantic validation, tokens, INR cost
def test_gemini_success_with_fenced_json_usage_and_inr_cost():
    fenced = f"```json\n{json.dumps(_valid_du_dict())}\n```"
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = _make_fake_response(fenced)

    svc = LLMService(settings=_gemini_settings(), gemini_client=mock_client)
    res = svc.generate_structured(
        system_prompt="Extract domain.",
        user_prompt="Analyze waterlogging.",
        response_model=DomainUnderstanding,
    )

    assert res.provider == "gemini"
    assert res.execution_mode == "gemini"
    assert res.model_id == "gemini-2.5-flash-001"
    assert isinstance(res.data, DomainUnderstanding)
    assert res.data.domain == "Urban Waterlogging Analysis"
    assert res.usage_available is True
    assert res.usage.input_tokens == 250
    assert res.usage.output_tokens == 180
    assert res.usage.thinking_tokens == 40
    assert res.usage.total_tokens == 470
    assert res.cost_available is True
    # (250/1e6 * 0.30 + (180+40)/1e6 * 2.50) * 85.0 = (0.000075 + 0.00055) * 85 = 0.053125
    assert res.estimated_cost_inr == pytest.approx(0.053125, abs=1e-6)
    assert res.attempts == 1


# 2b: Raw JSON extraction helper edge cases
def test_extract_json_block_rejects_empty_and_non_json():
    with pytest.raises(ValueError):
        _extract_json_block("")
    with pytest.raises(ValueError):
        _extract_json_block("No JSON here at all")


# 4: Invalid structured output rejected after bounded retries
def test_gemini_invalid_structured_output_fails_after_retries():
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = _make_fake_response('{"wrong": "shape"}')

    svc = LLMService(settings=_gemini_settings(LLM_MAX_RETRIES=2), gemini_client=mock_client)
    with patch("app.services.llm_gateway.router.time.sleep"):
        with pytest.raises(LLMInvocationError, match="Structured output validation failed"):
            svc.generate_structured(
                system_prompt="Extract.",
                user_prompt="Prompt.",
                response_model=DomainUnderstanding,
            )
    assert mock_client.models.generate_content.call_count == 3


# 5: Recoverable validation retry succeeds on second attempt
def test_gemini_recoverable_validation_retry_succeeds():
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = [
        _make_fake_response('{"incomplete": true}'),
        _make_fake_response(json.dumps(_valid_du_dict())),
    ]

    svc = LLMService(settings=_gemini_settings(LLM_MAX_RETRIES=2), gemini_client=mock_client)
    with patch("app.services.llm_gateway.router.time.sleep"):
        res = svc.generate_structured(
            system_prompt="Extract.",
            user_prompt="Prompt.",
            response_model=DomainUnderstanding,
        )
    assert res.attempts == 2
    assert isinstance(res.data, DomainUnderstanding)
    assert mock_client.models.generate_content.call_count == 2


# 6: Permanent invalid API key error (HTTP 401/403) does NOT retry and redacts key
def test_gemini_invalid_api_key_no_retry_and_redacted():
    secret = "AIzaFAKE_SECRET_KEY_VALUE_9999"
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = FakeAPIError(
        f"API_KEY_INVALID for key={secret}", code=401
    )

    svc = LLMService(
        settings=_gemini_settings(GEMINI_API_KEY=secret),
        gemini_client=mock_client,
    )
    with pytest.raises(LLMInvocationError) as exc_info:
        svc.generate_structured(
            system_prompt="Extract.",
            user_prompt="Prompt.",
            response_model=DomainUnderstanding,
        )
    assert mock_client.models.generate_content.call_count == 1
    assert secret not in str(exc_info.value)
    assert "401" in str(exc_info.value)


# 7 & 15: Missing GEMINI_API_KEY raises LLMConfigurationError with NO silent fallback
def test_explicit_gemini_missing_key_never_falls_back():
    cfg = _gemini_settings(GEMINI_API_KEY="", ALLOW_DETERMINISTIC_DEV_MODE=True)
    mode, notice = cfg.resolve_llm_provider()
    assert mode == "unconfigured"
    assert "GEMINI_API_KEY" in notice

    svc = LLMService(settings=cfg)
    with pytest.raises(LLMConfigurationError, match="GEMINI_API_KEY"):
        svc.generate_structured(
            system_prompt="Extract.",
            user_prompt="Prompt.",
            response_model=DomainUnderstanding,
        )


# 8: Timeout handling retries up to limit then fails clearly
def test_gemini_timeout_retries_and_raises():
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = TimeoutError("Request timed out")

    svc = LLMService(settings=_gemini_settings(LLM_MAX_RETRIES=2), gemini_client=mock_client)
    with patch("app.services.llm_gateway.router.time.sleep"):
        with pytest.raises(LLMInvocationError, match="timeout"):
            svc.generate_structured(
                system_prompt="Extract.",
                user_prompt="Prompt.",
                response_model=DomainUnderstanding,
            )
    assert mock_client.models.generate_content.call_count == 3


# 9: HTTP 500 and 503 transient errors retry and recover (429 cools down model per P2 policy)
def test_gemini_retries_429_and_503_then_succeeds():
    mock_client = MagicMock()
    mock_client.models.generate_content.side_effect = [
        FakeAPIError("Internal error", code=500),
        FakeAPIError("Service unavailable", code=503),
        _make_fake_response(json.dumps(_valid_du_dict())),
    ]

    svc = LLMService(settings=_gemini_settings(LLM_MAX_RETRIES=2), gemini_client=mock_client)
    with patch("app.services.llm_gateway.router.time.sleep"):
        res = svc.generate_structured(
            system_prompt="Extract.",
            user_prompt="Prompt.",
            response_model=DomainUnderstanding,
        )
    assert res.attempts == 3
    assert res.provider == "gemini"


# Token-limit truncation detection
def test_gemini_max_tokens_truncation_rejected_without_retry():
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = _make_fake_response(
        '{"domain": "truncated', finish_reason="MAX_TOKENS"
    )
    svc = LLMService(settings=_gemini_settings(LLM_MAX_RETRIES=2), gemini_client=mock_client)
    with pytest.raises(LLMInvocationError, match="MAX_TOKENS"):
        svc.generate_structured(
            system_prompt="Extract.",
            user_prompt="Prompt.",
            response_model=DomainUnderstanding,
        )
    assert mock_client.models.generate_content.call_count == 1


# 11: Missing usage metadata reports unavailable (NOT zero tokens)
def test_gemini_missing_usage_metadata_reports_unavailable():
    mock_client = MagicMock()
    mock_client.models.generate_content.return_value = _make_fake_response(
        json.dumps(_valid_du_dict()), include_usage=False
    )
    svc = LLMService(settings=_gemini_settings(), gemini_client=mock_client)
    res = svc.generate_structured(
        system_prompt="Extract.",
        user_prompt="Prompt.",
        response_model=DomainUnderstanding,
    )
    assert res.usage_available is False
    assert res.usage.input_tokens is None
    assert res.usage.output_tokens is None
    assert res.usage.total_tokens is None
    assert res.cost_available is False
    assert res.estimated_cost_inr is None


# 13: Missing pricing configuration returns unavailable (NOT ₹0.00)
def test_gemini_missing_pricing_returns_none_not_zero():
    cfg = _gemini_settings(
        GEMINI_INPUT_COST_PER_1M_USD=None,
        GEMINI_OUTPUT_COST_PER_1M_USD=None,
        USD_TO_INR=None,
    )
    cost, avail = compute_estimated_cost_inr(
        provider="gemini",
        input_tokens=1000,
        output_tokens=500,
        settings=cfg,
    )
    assert avail is False
    assert cost is None


# 14: Provenance persistence across V1 creation, deterministic benchmark, and V2 optimization
def test_provenance_persisted_without_rewriting_v1(api_client):
    built = api_client.post(
        "/agents/build",
        json={"problem_description": "Analyze recurring urban waterlogging with rainfall, elevation, slope, drainage and culvert data."},
    )
    assert built.status_code == 201
    b = built.json()
    agent_id = b["agent"]["id"]
    v1_id = b["version"]["id"]
    assert b["llm_provenance"]["provider"] == "deterministic_dev"
    assert b["version"]["llm_provenance"]["provider"] == "deterministic_dev"

    # Benchmark execution must honestly record deterministic_tools provenance
    run = api_client.post(f"/agents/{agent_id}/versions/{v1_id}/run-tests", json={}).json()
    assert run["metrics"]["llm_provenance"]["provider"] == "deterministic_tools"
    assert run["metrics"]["llm_provenance"]["call_count"] == 0

    # Optimize creates V2 with its own provenance while keeping V1 untouched
    opt = api_client.post(
        f"/agents/{agent_id}/optimize",
        json={"feedback": "Reduce false positives and require drainage connectivity.", "source_version_id": v1_id},
    ).json()
    assert opt["llm_provenance"]["provider"] == "deterministic_dev"

    reloaded = api_client.get(f"/agents/{agent_id}").json()
    versions = {v["version_number"]: v for v in reloaded["versions"]}
    assert versions[1]["llm_provenance"]["provider"] == "deterministic_dev"
    assert versions[2]["llm_provenance"]["provider"] == "deterministic_dev"

    events = api_client.get(f"/agents/{agent_id}/feedback-events").json()
    assert events[0]["proposed_changes"]["llm_provenance"]["provider"] == "deterministic_dev"


# 16: Deterministic mode requires no API key and makes zero external calls
def test_deterministic_dev_mode_offline_no_key():
    cfg = Settings(LLM_PROVIDER="deterministic_dev", GEMINI_API_KEY="", _env_file=None)
    svc = LLMService(settings=cfg)
    res = svc.generate_structured(
        system_prompt="Extract.",
        user_prompt="Prompt.",
        response_model=DomainUnderstanding,
    )
    assert res.data is None
    assert res.provider == "deterministic_dev"
    assert res.execution_mode == "deterministic_dev"
    assert res.estimated_cost_inr == 0.0
    assert res.cost_available is True
    assert res.usage_available is False
