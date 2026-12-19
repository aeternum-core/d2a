"""Explicit, deterministic bootstrap helpers for default D2A domain bundles.

Does NOT register anything at import time; callers explicitly opt in.
"""

from __future__ import annotations

import threading

from app.domains.cold_chain import build_cold_chain_bundle
from app.domains.registry import DomainRegistry, create_isolated_registry
from app.domains.waterlogging import build_waterlogging_bundle

_app_registry_lock = threading.Lock()
_app_registry: DomainRegistry | None = None


def register_default_domains(registry: DomainRegistry) -> DomainRegistry:
    """Explicitly register the default domain bundles into the given registry."""
    registry.register(build_waterlogging_bundle())
    registry.register(build_cold_chain_bundle())
    return registry


def create_default_registry() -> DomainRegistry:
    """Return a fresh isolated registry populated with the default domains."""
    return register_default_domains(create_isolated_registry())


def init_app_registry() -> DomainRegistry:
    """Initialize the single process-local application registry explicitly during startup.

    If already initialized, returns the existing instance without re-registering
    duplicate domains (idempotent across FastAPI TestClient re-entries).
    """
    global _app_registry
    with _app_registry_lock:
        if _app_registry is None:
            _app_registry = create_default_registry()
        return _app_registry


def get_app_registry() -> DomainRegistry:
    """Return the initialized process-local application registry (lazy fallback for CLI/tests)."""
    global _app_registry
    with _app_registry_lock:
        if _app_registry is None:
            _app_registry = create_default_registry()
        return _app_registry


def reset_app_registry() -> None:
    """Reset the process-local application registry reference (for isolated testing only)."""
    global _app_registry
    with _app_registry_lock:
        _app_registry = None
