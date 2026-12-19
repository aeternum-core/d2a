"""Provider-agnostic LLM adapter supporting Google Gemini, OpenAI-compatible APIs,
and an explicitly labeled Deterministic Development Mode.

Never pretends an LLM succeeded when deterministic logic was executed or a call failed.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, TypeVar

from pydantic import BaseModel

from app.config import Settings, get_settings
from app.utils.logging import get_logger

logger = get_logger(__name__)

T = TypeVar("T", bound=BaseModel)


class LLMConfigurationError(RuntimeError):
    """Raised when no valid LLM provider is configured and dev mode is disabled."""


class LLMInvocationError(RuntimeError):
    """Raised when a configured LLM provider fails to return a valid response."""


@dataclass
class TokenUsage:
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    provider: str = "deterministic_dev"
    model: str = "none"

    def estimated_cost_inr(self, settings: Settings | None = None) -> float:
        if self.provider == "deterministic_dev" or (self.input_tokens == 0 and self.output_tokens == 0):
            return 0.0
        cfg = settings or get_settings()
        usd = (
            (self.input_tokens / 1_000_000.0) * cfg.llm_input_price_per_1m_tokens_usd
            + (self.output_tokens / 1_000_000.0) * cfg.llm_output_price_per_1m_tokens_usd
        )
        return round(usd * cfg.usd_to_inr_rate, 4)

    def add(self, other: "TokenUsage") -> None:
        self.input_tokens += other.input_tokens
        self.output_tokens += other.output_tokens
        self.total_tokens += other.total_tokens

    def to_dict(self, settings: Settings | None = None) -> dict[str, Any]:
        return {
            "provider": self.provider,
            "model": self.model,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "estimated_cost_inr": self.estimated_cost_inr(settings),
        }


@dataclass
class StructuredLLMResult:
    data: Any
    execution_mode: str
    provider_notice: str
    usage: TokenUsage = field(default_factory=TokenUsage)


def _extract_json_block(text: str) -> dict[str, Any]:
    """Parse JSON from raw text or a fenced markdown JSON block."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No valid JSON object found in LLM response.")
    return json.loads(cleaned[start : end + 1])


class LLMService:
    """Unified adapter over Gemini (google-genai) and OpenAI-compatible SDK."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    def get_status(self) -> dict[str, Any]:
        mode, notice = self.settings.resolve_llm_provider()
        model = (
            self.settings.gemini_model
            if mode == "gemini"
            else self.settings.openai_compatible_model
            if mode == "openai_compatible"
            else None
        )
        return {
            "mode": mode,
            "configured": mode != "unconfigured",
            "is_live_llm": mode in ("gemini", "openai_compatible"),
            "model": model,
            "notice": notice,
            "pricing_assumptions": {
                "usd_to_inr_rate": self.settings.usd_to_inr_rate,
                "input_price_per_1m_tokens_usd": self.settings.llm_input_price_per_1m_tokens_usd,
                "output_price_per_1m_tokens_usd": self.settings.llm_output_price_per_1m_tokens_usd,
            },
        }

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        response_model: type[T],
    ) -> StructuredLLMResult:
        """Call the configured LLM provider and validate output against a Pydantic model.

        If mode is deterministic_dev, returns data=None so caller explicitly invokes
        deterministic logic and labels execution_mode='deterministic_dev'.
        """
        mode, notice = self.settings.resolve_llm_provider()

        if mode == "unconfigured":
            raise LLMConfigurationError(notice)

        if mode == "deterministic_dev":
            return StructuredLLMResult(
                data=None,
                execution_mode="deterministic_dev",
                provider_notice=notice,
                usage=TokenUsage(provider="deterministic_dev", model="deterministic_rules"),
            )

        schema_json = json.dumps(response_model.model_json_schema(), indent=2)
        full_prompt = (
            f"{user_prompt}\n\n"
            f"Return ONLY a valid JSON object matching this exact JSON Schema:\n{schema_json}"
        )

        if mode == "gemini":
            return self._call_gemini(system_prompt, full_prompt, response_model, notice)

        return self._call_openai_compatible(system_prompt, full_prompt, response_model, notice)

    def _call_gemini(
        self,
        system_prompt: str,
        prompt: str,
        response_model: type[T],
        notice: str,
    ) -> StructuredLLMResult:
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=self.settings.gemini_api_key.strip())
            response = client.models.generate_content(
                model=self.settings.gemini_model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=0.1,
                    response_mime_type="application/json",
                ),
            )
            raw_text = response.text or ""
            parsed = _extract_json_block(raw_text)
            validated = response_model.model_validate(parsed)

            meta = getattr(response, "usage_metadata", None)
            in_tok = int(getattr(meta, "prompt_token_count", 0) or 0)
            out_tok = int(getattr(meta, "candidates_token_count", 0) or 0)
            total_tok = int(getattr(meta, "total_token_count", in_tok + out_tok) or (in_tok + out_tok))
            usage = TokenUsage(
                input_tokens=in_tok,
                output_tokens=out_tok,
                total_tokens=total_tok,
                provider="gemini",
                model=self.settings.gemini_model,
            )
            return StructuredLLMResult(
                data=validated,
                execution_mode="gemini",
                provider_notice=notice,
                usage=usage,
            )
        except Exception as exc:
            logger.error("Gemini invocation failed: %s", exc)
            raise LLMInvocationError(f"Google Gemini request failed: {exc}") from exc

    def _call_openai_compatible(
        self,
        system_prompt: str,
        prompt: str,
        response_model: type[T],
        notice: str,
    ) -> StructuredLLMResult:
        try:
            from openai import OpenAI

            client = OpenAI(
                api_key=self.settings.openai_compatible_api_key.strip(),
                base_url=self.settings.openai_compatible_base_url.strip(),
                timeout=30.0,
            )
            completion = client.chat.completions.create(
                model=self.settings.openai_compatible_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                response_format={"type": "json_object"},
            )
            raw_text = completion.choices[0].message.content or ""
            parsed = _extract_json_block(raw_text)
            validated = response_model.model_validate(parsed)

            u = getattr(completion, "usage", None)
            in_tok = int(getattr(u, "prompt_tokens", 0) or 0)
            out_tok = int(getattr(u, "completion_tokens", 0) or 0)
            total_tok = int(getattr(u, "total_tokens", in_tok + out_tok) or (in_tok + out_tok))
            usage = TokenUsage(
                input_tokens=in_tok,
                output_tokens=out_tok,
                total_tokens=total_tok,
                provider="openai_compatible",
                model=self.settings.openai_compatible_model,
            )
            return StructuredLLMResult(
                data=validated,
                execution_mode="openai_compatible",
                provider_notice=notice,
                usage=usage,
            )
        except Exception as exc:
            logger.error("OpenAI-compatible invocation failed: %s", exc)
            raise LLMInvocationError(f"OpenAI-compatible provider request failed: {exc}") from exc
