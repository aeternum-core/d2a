"""Google Gemini adapter reusing installed google-genai 1.75.0 SDK.

Single-attempt pure adapter (retry/backoff/fallback owned centrally by ModelRouter):
- Omits custom temperature/top_p/top_k for Gemini 4 thinking-capable models.
- Raises/omits max_output_tokens cap for thinking models so JSON never truncates silently.
- Detects MAX_TOKENS explicitly as VALIDATION_ERROR.
- Extracts real prompt/candidates/thoughts/total token counts without fabricating zeros.
"""

from __future__ import annotations

import time
from typing import Any

import httpx

from app.services.llm_gateway.adapters.base import parse_retry_after, sanitize_secret_text
from app.services.llm_gateway.types import (
    AdapterError,
    AdapterResponse,
    ErrorClass,
    GatewayRequest,
    ModelConfig,
    ProviderConfig,
)


def _classify_gemini_error(exc: Exception, *, secret: str, provider_id: str, model_id: str) -> AdapterError:
    code = getattr(exc, "code", None)
    status_code = int(code) if isinstance(code, (int, float)) else None
    response_obj = getattr(exc, "response", None)
    headers = getattr(response_obj, "headers", None) if response_obj else None
    retry_after = parse_retry_after(headers)
    safe_msg = sanitize_secret_text(str(exc), (secret,))
    lower = safe_msg.lower()

    if status_code in (401, 403) or any(
        k in lower for k in ("api_key_invalid", "api key not valid", "permission denied", "unauthenticated")
    ):
        return AdapterError(
            f"Google Gemini authentication failed (HTTP {status_code or 401}). Check GEMINI_API_KEY.",
            error_class=ErrorClass.AUTH_CONFIG,
            status_code=status_code or 401,
            provider=provider_id,
            model_id=model_id,
        )

    if status_code == 404 or "not found" in lower or "no longer available" in lower:
        return AdapterError(
            f"Gemini model '{model_id}' unavailable (HTTP 404): {safe_msg}",
            error_class=ErrorClass.MODEL_UNAVAILABLE,
            status_code=404,
            provider=provider_id,
            model_id=model_id,
        )

    if status_code == 429 or any(k in lower for k in ("resource_exhausted", "rate limit", "quota exceeded")):
        return AdapterError(
            f"Gemini model '{model_id}' rate-limited (HTTP 429): {safe_msg}",
            error_class=ErrorClass.RATE_LIMIT,
            status_code=429,
            retry_after_s=retry_after,
            provider=provider_id,
            model_id=model_id,
        )

    if status_code in (500, 502, 503, 504) or "unavailable" in lower or "high demand" in lower:
        return AdapterError(
            f"Gemini model '{model_id}' transient server error (HTTP {status_code or 503}): {safe_msg}",
            error_class=ErrorClass.TRANSIENT_SERVER,
            status_code=status_code or 503,
            retry_after_s=retry_after,
            provider=provider_id,
            model_id=model_id,
        )

    if isinstance(exc, (TimeoutError, ConnectionError, httpx.TimeoutException, httpx.NetworkError)) or any(
        k in lower for k in ("timeout", "timed out", "connection reset", "connection refused")
    ):
        return AdapterError(
            f"Gemini model '{model_id}' network/timeout error: {safe_msg}",
            error_class=ErrorClass.NETWORK_TIMEOUT,
            status_code=status_code,
            provider=provider_id,
            model_id=model_id,
        )

    if status_code == 400:
        return AdapterError(
            f"Gemini rejected request (HTTP 400): {safe_msg}",
            error_class=ErrorClass.AUTH_CONFIG,
            status_code=400,
            provider=provider_id,
            model_id=model_id,
        )

    return AdapterError(
        f"Gemini invocation error: {safe_msg}",
        error_class=ErrorClass.TRANSIENT_SERVER,
        status_code=status_code,
        provider=provider_id,
        model_id=model_id,
    )


class GeminiAdapter:
    """Pure single-call Google Gemini adapter using google-genai 1.75.0."""

    provider_id = "gemini"

    def __init__(self, provider_config: ProviderConfig, client: Any = None) -> None:
        self.config = provider_config
        self._client = client

    def _create_client(self, timeout_s: float) -> tuple[Any, httpx.Client | None]:
        if self._client is not None:
            return self._client, None
        from google import genai
        from google.genai import types

        bounded_timeout = max(float(timeout_s), 0.05)
        http_client = httpx.Client(
            timeout=httpx.Timeout(
                connect=min(bounded_timeout, 10.0),
                read=bounded_timeout,
                write=bounded_timeout,
                pool=min(bounded_timeout, 5.0),
            )
        )
        # Disable hidden nested tenacity retries in google-genai — ModelRouter owns retries!
        client = genai.Client(
            api_key=self.config.api_key.strip(),
            http_options=types.HttpOptions(
                timeout=int(max(bounded_timeout, 0.05) * 1000),
                httpx_client=http_client,
                retry_options=types.HttpRetryOptions(attempts=1),
            ),
        )
        return client, http_client

    def invoke(self, request: GatewayRequest, model: ModelConfig) -> AdapterResponse:
        if not self.config.api_key.strip():
            raise AdapterError(
                "GEMINI_API_KEY is missing.",
                error_class=ErrorClass.AUTH_CONFIG,
                provider=self.provider_id,
                model_id=model.model_id,
            )

        if request.cancel_token and request.cancel_token.is_cancelled:
            raise AdapterError(
                f"Gemini model '{model.model_id}' cancelled before dispatch (workflow deadline exceeded).",
                error_class=ErrorClass.NETWORK_TIMEOUT,
                status_code=504,
                provider=self.provider_id,
                model_id=model.model_id,
            )

        from google.genai import types

        secret = self.config.api_key.strip()
        client, owned_http_client = self._create_client(request.timeout_s)
        cancel_token = request.cancel_token

        def _abort() -> None:
            if owned_http_client is not None:
                try:
                    owned_http_client.close()
                except Exception:
                    pass
                try:
                    client.close()
                except Exception:
                    pass

        if cancel_token is not None and owned_http_client is not None:
            cancel_token.register_closer(_abort)

        is_gemini_4 = model.model_id.lower().startswith("gemini-4") or model.capabilities.is_thinking_model
        config_kwargs: dict[str, Any] = {
            "system_instruction": request.system_prompt,
            "response_mime_type": "application/json",
        }

        # Do NOT send custom temperature/top_p/top_k to Gemini 4 / non-sampling models
        if not is_gemini_4 and model.capabilities.supports_custom_sampling and request.temperature is not None:
            config_kwargs["temperature"] = request.temperature

        # Omit restrictive max_output_tokens cap on thinking-capable Gemini 4 models unless explicitly configured on model
        if is_gemini_4:
            if model.max_output_tokens is not None:
                config_kwargs["max_output_tokens"] = model.max_output_tokens
        else:
            cap = request.max_output_tokens or model.max_output_tokens
            if cap is not None:
                config_kwargs["max_output_tokens"] = cap

        start = time.perf_counter()
        try:
            response = client.models.generate_content(
                model=model.model_id,
                contents=request.user_prompt,
                config=types.GenerateContentConfig(**config_kwargs),
            )
        except AdapterError:
            raise
        except Exception as exc:
            if cancel_token is not None and cancel_token.is_cancelled:
                raise AdapterError(
                    f"Gemini model '{model.model_id}' aborted by workflow deadline cancellation.",
                    error_class=ErrorClass.NETWORK_TIMEOUT,
                    status_code=504,
                    provider=self.provider_id,
                    model_id=model.model_id,
                ) from exc
            raise _classify_gemini_error(
                exc, secret=secret, provider_id=self.provider_id, model_id=model.model_id
            ) from exc
        finally:
            if cancel_token is not None and owned_http_client is not None:
                cancel_token.unregister_closer(_abort)
            if owned_http_client is not None:
                _abort()

        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)

        candidates = getattr(response, "candidates", None) or []
        finish_reason = str(getattr(candidates[0], "finish_reason", None)) if candidates else None
        if finish_reason and "MAX_TOKENS" in finish_reason.upper():
            raise AdapterError(
                f"Gemini model '{model.model_id}' response truncated at MAX_TOKENS.",
                error_class=ErrorClass.VALIDATION_ERROR,
                provider=self.provider_id,
                model_id=model.model_id,
            )

        meta = getattr(response, "usage_metadata", None)

        def _opt_int(attr: str) -> int | None:
            val = getattr(meta, attr, None) if meta is not None else None
            return int(val) if val is not None else None

        in_tok = _opt_int("prompt_token_count")
        out_tok = _opt_int("candidates_token_count")
        think_tok = _opt_int("thoughts_token_count")
        total_tok = _opt_int("total_token_count")
        usage_avail = (in_tok is not None) or (out_tok is not None) or (total_tok is not None)
        actual_model = getattr(response, "model_version", None) or model.model_id

        return AdapterResponse(
            raw_text=getattr(response, "text", None) or "",
            provider=self.provider_id,
            model_id=actual_model,
            finish_reason=finish_reason,
            input_tokens=in_tok,
            output_tokens=out_tok,
            thinking_tokens=think_tok,
            total_tokens=total_tok,
            usage_available=usage_avail,
            latency_ms=latency_ms,
        )
