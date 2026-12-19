"""Provider adapter protocol and shared JSON/redaction helpers."""

from __future__ import annotations

import json
import re
from typing import Protocol

from app.services.llm_gateway.types import AdapterResponse, GatewayRequest, ModelConfig
from app.utils.logging import redact_secrets


def sanitize_secret_text(text: str, secrets: tuple[str, ...] = ()) -> str:
    """Mask known credentials and common secret assignments in error/log text."""
    cleaned = redact_secrets(text)
    for s in secrets:
        if s and len(s) >= 6:
            cleaned = cleaned.replace(s, "***REDACTED***")
    return cleaned


def extract_json_object(text: str) -> str:
    """Extract a JSON object string from raw text or fenced markdown JSON."""
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("LLM returned empty response text.")
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No valid JSON object found in LLM response.")
    candidate = cleaned[start : end + 1]
    # Validate syntactic JSON early for crisp error classification
    json.loads(candidate)
    return candidate


def parse_retry_after(headers: object) -> float | None:
    """Parse HTTP Retry-After (seconds) safely from provider response headers."""
    if not headers:
        return None
    getter = getattr(headers, "get", None)
    if not callable(getter):
        return None
    for name in ("retry-after", "Retry-After", "x-ratelimit-reset-requests"):
        raw = getter(name)
        if raw is None:
            continue
        val = str(raw).strip().rstrip("s")
        try:
            secs = float(val)
            if secs >= 0:
                return min(secs, 300.0)
        except ValueError:
            continue
    return None


class LLMProviderAdapter(Protocol):
    """Common interface implemented by all D2A gateway provider adapters."""

    provider_id: str

    def invoke(self, request: GatewayRequest, model: ModelConfig) -> AdapterResponse:
        """Execute a single pure provider call (no internal retries, no DB writes)."""
        ...
