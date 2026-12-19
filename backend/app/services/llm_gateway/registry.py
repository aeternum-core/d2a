"""Builds the configurable ProviderConfig & ModelConfig catalog from Settings."""

from __future__ import annotations

from app.config import Settings
from app.services.llm_gateway.types import (
    ModelCapabilities,
    ModelConfig,
    ProviderConfig,
    TaskProfile,
)


def _gemini_model_capabilities(model_id: str) -> ModelCapabilities:
    lower = model_id.lower()
    is_g4 = lower.startswith("gemini-4")
    is_pro = "pro" in lower
    is_lite = "lite" in lower
    return ModelCapabilities(
        supports_json_schema=False,  # Client-side Pydantic validation enforced over json_object mode
        supports_json_mode=True,
        supports_tools=True,
        max_context_tokens=1_048_576,
        reasoning_tier="heavy" if (is_g4 or is_pro) else ("fast" if is_lite else "medium"),
        is_free_tier=True,  # Google AI Studio free-tier eligible; never treated as guaranteed SLA
        is_thinking_model=is_g4 or is_pro,
        supports_custom_sampling=not is_g4,  # Gemini 4 thinking models reject custom sampling params
    )


def build_catalog(settings: Settings) -> tuple[dict[str, ProviderConfig], list[ModelConfig]]:
    """Construct providers and explicitly declared model candidates from Settings."""
    providers: dict[str, ProviderConfig] = {}
    models: list[ModelConfig] = []

    requested = settings.llm_provider.strip().lower()

    # 1. Google Gemini
    gemini_enabled = bool(settings.gemini_api_key.strip())
    providers["gemini"] = ProviderConfig(
        provider_id="gemini",
        display_name="Google Gemini",
        enabled=gemini_enabled,
        is_paid=False,
        api_key=settings.gemini_api_key.strip(),
        rpm_limit=15,
        max_concurrency=2,
    )
    if gemini_enabled and settings.gemini_model.strip():
        primary_id = settings.gemini_model.strip()
        primary_caps = _gemini_model_capabilities(primary_id)
        models.append(
            ModelConfig(
                provider_id="gemini",
                model_id=primary_id,
                capabilities=primary_caps,
                priority=10,
                input_cost_per_1m_usd=settings.gemini_input_cost_per_1m_usd,
                output_cost_per_1m_usd=settings.gemini_output_cost_per_1m_usd,
                max_output_tokens=None if primary_caps.is_thinking_model else settings.llm_max_output_tokens,
                rpm_limit=15,
                max_concurrency=2,
            )
        )
        fb = settings.gemini_fallback_model.strip()
        if fb and fb != primary_id:
            fb_caps = _gemini_model_capabilities(fb)
            models.append(
                ModelConfig(
                    provider_id="gemini",
                    model_id=fb,
                    capabilities=fb_caps,
                    priority=20,
                    input_cost_per_1m_usd=settings.gemini_input_cost_per_1m_usd,
                    output_cost_per_1m_usd=settings.gemini_output_cost_per_1m_usd,
                    max_output_tokens=None if fb_caps.is_thinking_model else settings.llm_max_output_tokens,
                    rpm_limit=15,
                    max_concurrency=2,
                )
            )

    # 2. OpenRouter (optional OpenAI-compatible)
    or_enabled = bool(settings.openrouter_api_key.strip() and settings.openrouter_model.strip())
    providers["openrouter"] = ProviderConfig(
        provider_id="openrouter",
        display_name="OpenRouter",
        enabled=or_enabled,
        is_paid=not settings.openrouter_model_is_free,
        api_key=settings.openrouter_api_key.strip(),
        base_url=settings.openrouter_base_url.strip(),
        rpm_limit=20,
        max_concurrency=2,
    )
    if or_enabled:
        models.append(
            ModelConfig(
                provider_id="openrouter",
                model_id=settings.openrouter_model.strip(),
                capabilities=ModelCapabilities(
                    supports_json_schema=settings.openrouter_supports_json_schema,
                    supports_json_mode=True,
                    supports_tools=False,
                    max_context_tokens=131_072,
                    reasoning_tier="medium",
                    is_free_tier=settings.openrouter_model_is_free,
                ),
                priority=30,
                rpm_limit=20,
                max_concurrency=2,
            )
        )

    # 3. Local Ollama (optional zero-cost local endpoint)
    ollama_enabled = bool(settings.ollama_enabled and settings.ollama_model.strip())
    providers["ollama"] = ProviderConfig(
        provider_id="ollama",
        display_name="Ollama (Local)",
        enabled=ollama_enabled,
        is_paid=False,
        base_url=settings.ollama_base_url.strip(),
        rpm_limit=60,
        max_concurrency=1,
    )
    if ollama_enabled:
        models.append(
            ModelConfig(
                provider_id="ollama",
                model_id=settings.ollama_model.strip(),
                capabilities=ModelCapabilities(
                    supports_json_schema=False,
                    supports_json_mode=True,
                    supports_tools=False,
                    max_context_tokens=32_768,
                    reasoning_tier="fast",
                    is_free_tier=True,
                ),
                priority=40,
                allowed_profiles=(TaskProfile.STRUCTURED_FAST, TaskProfile.REASONING_MEDIUM),
                rpm_limit=60,
                max_concurrency=1,
            )
        )

    # 4. OpenAI BYOK (optional PAID provider — requires explicit opt-in)
    oa_key = bool(settings.openai_compatible_api_key.strip())
    oa_opted_in = settings.openai_byok_enabled or requested in ("openai", "openai_compatible")
    oa_enabled = oa_key and oa_opted_in
    providers["openai_compatible"] = ProviderConfig(
        provider_id="openai_compatible",
        display_name="OpenAI-Compatible (BYOK)",
        enabled=oa_enabled,
        is_paid=True,
        api_key=settings.openai_compatible_api_key.strip(),
        base_url=settings.openai_compatible_base_url.strip(),
        rpm_limit=30,
        max_concurrency=2,
    )
    if oa_enabled and settings.openai_compatible_model.strip():
        models.append(
            ModelConfig(
                provider_id="openai_compatible",
                model_id=settings.openai_compatible_model.strip(),
                capabilities=ModelCapabilities(
                    supports_json_schema=True,
                    supports_json_mode=True,
                    supports_tools=True,
                    max_context_tokens=128_000,
                    reasoning_tier="medium",
                    is_free_tier=False,
                ),
                priority=50 if requested not in ("openai", "openai_compatible") else 5,
                rpm_limit=30,
                max_concurrency=2,
            )
        )

    # 5. Deterministic Development Provider (explicit offline mode only)
    providers["deterministic_dev"] = ProviderConfig(
        provider_id="deterministic_dev",
        display_name="Deterministic Dev (Offline)",
        enabled=(requested == "deterministic_dev") or settings.allow_deterministic_dev_mode,
        is_paid=False,
    )
    models.append(
        ModelConfig(
            provider_id="deterministic_dev",
            model_id="deterministic_rules",
            capabilities=ModelCapabilities(
                supports_json_schema=False,
                supports_json_mode=True,
                supports_tools=False,
                max_context_tokens=1_000_000,
                reasoning_tier="fast",
                is_free_tier=True,
            ),
            priority=999,
        )
    )

    return providers, models
