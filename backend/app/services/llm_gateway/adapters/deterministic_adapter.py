"""Explicit offline deterministic adapter (zero network calls)."""

from __future__ import annotations

from app.services.llm_gateway.types import AdapterResponse, GatewayRequest, ModelConfig


class DeterministicAdapter:
    """Returns an explicit empty sentinel so callers invoke deterministic logic."""

    provider_id = "deterministic_dev"

    def invoke(self, request: GatewayRequest, model: ModelConfig) -> AdapterResponse:
        return AdapterResponse(
            raw_text="",
            provider="deterministic_dev",
            model_id="deterministic_rules",
            finish_reason="DETERMINISTIC",
            input_tokens=None,
            output_tokens=None,
            thinking_tokens=None,
            total_tokens=None,
            usage_available=False,
            latency_ms=0.0,
        )
