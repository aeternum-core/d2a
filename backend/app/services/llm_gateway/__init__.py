"""D2A Intelligent Multi-Provider LLM Gateway (Phase 1, in-process).

Architecture notes:
- Gateway calls are strictly pure (zero database writes inside adapters or router).
- Provider health and model health are tracked separately.
- State (circuit breakers, RPM/TPM windows, concurrency semaphores) is process-local
  per FastAPI worker for Phase 1. Run a single Uvicorn worker. Interfaces are
  structured so a shared store (e.g. Redis) can replace them in a later phase.
"""
