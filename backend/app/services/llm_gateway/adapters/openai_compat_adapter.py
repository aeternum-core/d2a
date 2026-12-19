"""Reusable OpenAI-compatible adapter for OpenRouter, local Ollama, and optional OpenAI BYOK.

Provider-specific structured output safeguards:
- OpenRouter: passes response_format={"type":"json_schema","json_schema":{"name":...,"strict":True,"schema":...}}
  AND extra_body={"provider":{"require_parameters":True}} ONLY when model.capabilities.supports_json_schema is True.
- Local Ollama: supports response_format={"type":"json_object"} / json_schema on local HTTP endpoints.
  Cloud Ollama endpoints do not guarantee response_format enforcement — never assume it.
- OpenAI BYOK: uses strict json_schema when supports_json_schema is True, else json_object.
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


def _is_ollama_cloud_url(base_url: str | None) -> bool:
    if not base_url:
        return False
    lower = base_url.lower()
    return "ollama.com" in lower or ("cloud" in lower and "ollama" in lower)


def _classify_openai_error(exc: Exception, *, secret: str, provider_id: str, model_id: str) -> AdapterError:
    status_code = getattr(exc, "status_code", None)
    if not isinstance(status_code, int):
        code_attr = getattr(exc, "code", None)
        status_code = int(code_attr) if isinstance(code_attr, (int, float)) else None
    response_obj = getattr(exc, "response", None)
    headers = getattr(response_obj, "headers", None) if response_obj else None
    retry_after = parse_retry_after(headers)
    safe_msg = sanitize_secret_text(str(exc), (secret,))
    lower = safe_msg.lower()

    if status_code in (401, 403) or "invalid api key" in lower or "unauthorized" in lower:
        return AdapterError(
            f"{provider_id} authentication failed (HTTP {status_code or 401}). Check configured API key.",
            error_class=ErrorClass.AUTH_CONFIG,
            status_code=status_code or 401,
            provider=provider_id,
            model_id=model_id,
        )
    if status_code == 404 or "model not found" in lower or "does not exist" in lower:
        return AdapterError(
            f"{provider_id} model '{model_id}' unavailable (HTTP 404): {safe_msg}",
            error_class=ErrorClass.MODEL_UNAVAILABLE,
            status_code=404,
            provider=provider_id,
            model_id=model_id,
        )
    if status_code == 429 or "rate limit" in lower:
        return AdapterError(
            f"{provider_id} model '{model_id}' rate-limited (HTTP 429): {safe_msg}",
            error_class=ErrorClass.RATE_LIMIT,
            status_code=429,
            retry_after_s=retry_after,
            provider=provider_id,
            model_id=model_id,
        )
    if status_code in (500, 502, 503, 504):
        return AdapterError(
            f"{provider_id} model '{model_id}' transient server error (HTTP {status_code}): {safe_msg}",
            error_class=ErrorClass.TRANSIENT_SERVER,
            status_code=status_code,
            retry_after_s=retry_after,
            provider=provider_id,
            model_id=model_id,
        )
    if isinstance(exc, (TimeoutError, ConnectionError, httpx.TimeoutException, httpx.NetworkError)) or any(
        k in lower for k in ("timeout", "timed out", "connection error", "connection refused")
    ):
        return AdapterError(
            f"{provider_id} network/timeout error: {safe_msg}",
            error_class=ErrorClass.NETWORK_TIMEOUT,
            status_code=status_code,
            provider=provider_id,
            model_id=model_id,
        )
    if status_code == 400:
        return AdapterError(
            f"{provider_id} rejected request (HTTP 400): {safe_msg}",
            error_class=ErrorClass.AUTH_CONFIG,
            status_code=400,
            provider=provider_id,
            model_id=model_id,
        )
    return AdapterError(
        f"{provider_id} invocation error: {safe_msg}",
        error_class=ErrorClass.TRANSIENT_SERVER,
        status_code=status_code,
        provider=provider_id,
        model_id=model_id,
    )


class OpenAICompatibleAdapter:
    """Pure single-call adapter supporting OpenRouter, local Ollama, and OpenAI BYOK."""

    def __init__(self, provider_config: ProviderConfig, client: Any = None) -> None:
        self.provider_id = provider_config.provider_id
        self.config = provider_config
        self._client = client

    def _create_client(self, timeout_s: float) -> tuple[Any, httpx.Client | None]:
        if self._client is not None:
            return self._client, None
        from openai import OpenAI

        bounded_timeout = max(float(timeout_s), 0.05)
        http_client = httpx.Client(
            timeout=httpx.Timeout(
                connect=min(bounded_timeout, 10.0),
                read=bounded_timeout,
                write=bounded_timeout,
                pool=min(bounded_timeout, 5.0),
            )
        )
        # Ollama local endpoints accept a dummy key placeholder
        api_key = self.config.api_key.strip() or ("ollama" if self.provider_id == "ollama" else "")
        kwargs: dict[str, Any] = {
            "api_key": api_key,
            "base_url": self.config.base_url,
            "timeout": bounded_timeout,
            "max_retries": 0,  # Centralized retry ownership in ModelRouter — no nested retries!
            "http_client": http_client,
        }
        if self.config.extra_headers:
            kwargs["default_headers"] = dict(self.config.extra_headers)
        return OpenAI(**kwargs), http_client

    def build_request_kwargs(self, request: GatewayRequest, model: ModelConfig) -> dict[str, Any]:
        """Construct provider-specific request payload (public for clean unit testing)."""
        kwargs: dict[str, Any] = {
            "model": model.model_id,
            "messages": [
                {"role": "system", "content": request.system_prompt},
                {"role": "user", "content": request.user_prompt},
            ],
        }
        if model.capabilities.supports_custom_sampling and request.temperature is not None:
            kwargs["temperature"] = request.temperature

        max_tok = request.max_output_tokens or model.max_output_tokens
        if max_tok is not None:
            kwargs["max_tokens"] = max_tok

        # Structured output policy per provider & verified model capability
        if self.provider_id == "openrouter":
            if request.require_json_schema and model.capabilities.supports_json_schema:
                kwargs["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": request.response_model.__name__,
                        "strict": True,
                        "schema": request.response_model.model_json_schema(),
                    },
                }
                kwargs["extra_body"] = {"provider": {"require_parameters": True}}
            elif model.capabilities.supports_json_mode:
                kwargs["response_format"] = {"type": "json_object"}
        elif self.provider_id == "ollama":
            # Local Ollama supports response_format; Ollama cloud does NOT guarantee it.
            if not _is_ollama_cloud_url(self.config.base_url):
                if request.require_json_schema and model.capabilities.supports_json_schema:
                    kwargs["response_format"] = {
                        "type": "json_schema",
                        "json_schema": {
                            "name": request.response_model.__name__,
                            "schema": request.response_model.model_json_schema(),
                        },
                    }
                elif model.capabilities.supports_json_mode:
                    kwargs["response_format"] = {"type": "json_object"}
        else:
            # OpenAI BYOK / generic OpenAI-compatible
            if request.require_json_schema and model.capabilities.supports_json_schema:
                kwargs["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {
                        "name": request.response_model.__name__,
                        "strict": True,
                        "schema": request.response_model.model_json_schema(),
                    },
                }
            elif model.capabilities.supports_json_mode:
                kwargs["response_format"] = {"type": "json_object"}

        return kwargs

    def invoke(self, request: GatewayRequest, model: ModelConfig) -> AdapterResponse:
        secret = self.config.api_key.strip()
        if self.provider_id != "ollama" and not secret:
            raise AdapterError(
                f"{self.provider_id} API key is missing.",
                error_class=ErrorClass.AUTH_CONFIG,
                provider=self.provider_id,
                model_id=model.model_id,
            )

        if request.cancel_token and request.cancel_token.is_cancelled:
            raise AdapterError(
                f"{self.provider_id} model '{model.model_id}' cancelled before dispatch (workflow deadline exceeded).",
                error_class=ErrorClass.NETWORK_TIMEOUT,
                status_code=504,
                provider=self.provider_id,
                model_id=model.model_id,
            )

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

        kwargs = self.build_request_kwargs(request, model)
        start = time.perf_counter()
        try:
            completion = client.chat.completions.create(**kwargs)
        except AdapterError:
            raise
        except Exception as exc:
            if cancel_token is not None and cancel_token.is_cancelled:
                raise AdapterError(
                    f"{self.provider_id} model '{model.model_id}' aborted by workflow deadline cancellation.",
                    error_class=ErrorClass.NETWORK_TIMEOUT,
                    status_code=504,
                    provider=self.provider_id,
                    model_id=model.model_id,
                ) from exc
            raise _classify_openai_error(
                exc, secret=secret, provider_id=self.provider_id, model_id=model.model_id
            ) from exc
        finally:
            if cancel_token is not None and owned_http_client is not None:
                cancel_token.unregister_closer(_abort)
            if owned_http_client is not None:
                _abort()

        latency_ms = round((time.perf_counter() - start) * 1000.0, 3)
        choice = completion.choices[0]
        finish_reason = getattr(choice, "finish_reason", None)
        if finish_reason and str(finish_reason).lower() == "length":
            raise AdapterError(
                f"{self.provider_id} model '{model.model_id}' truncated response (finish_reason=length).",
                error_class=ErrorClass.VALIDATION_ERROR,
                provider=self.provider_id,
                model_id=model.model_id,
            )

        u = getattr(completion, "usage", None)
        in_tok = int(u.prompt_tokens) if (u is not None and getattr(u, "prompt_tokens", None) is not None) else None
        out_tok = int(u.completion_tokens) if (u is not None and getattr(u, "completion_tokens", None) is not None) else None
        total_tok = int(u.total_tokens) if (u is not None and getattr(u, "total_tokens", None) is not None) else None
        usage_avail = (in_tok is not None) or (out_tok is not None)

        raw_cost = getattr(u, "cost", None) if u is not None else None
        reported_cost = float(raw_cost) if isinstance(raw_cost, (int, float)) else None

        actual_model = getattr(completion, "model", None) or model.model_id
        return AdapterResponse(
            raw_text=choice.message.content or "",
            provider=self.provider_id,
            model_id=actual_model,
            finish_reason=str(finish_reason) if finish_reason is not None else None,
            input_tokens=in_tok,
            output_tokens=out_tok,
            thinking_tokens=None,
            total_tokens=total_tok,
            usage_available=usage_avail,
            provider_reported_cost_usd=reported_cost,
            latency_ms=latency_ms,
        )
