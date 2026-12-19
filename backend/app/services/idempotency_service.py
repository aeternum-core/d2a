"""Process-local idempotency cache protecting mutation routes against duplicate retries.

Scope notice (Phase 1):
State is in-memory per FastAPI/Uvicorn worker (TTL 15 minutes). Zero schema migrations
required. Prevents duplicate agent_versions, execution runs, or approvals when clients
retry the same mutation with an identical Idempotency-Key header or body field.
"""

from __future__ import annotations

import threading
import time
from typing import Any


class IdempotencyStore:
    """Thread-safe TTL cache mapping (operation_scope, key) -> cached response dict."""

    def __init__(self, ttl_seconds: float = 900.0, max_entries: int = 500) -> None:
        self._lock = threading.Lock()
        self._ttl = ttl_seconds
        self._max_entries = max_entries
        self._entries: dict[str, tuple[float, Any]] = {}

    def _prune(self, now: float) -> None:
        expired = [k for k, (exp, _) in self._entries.items() if exp <= now]
        for k in expired:
            self._entries.pop(k, None)
        while len(self._entries) > self._max_entries:
            oldest_key = min(self._entries, key=lambda k: self._entries[k][0])
            self._entries.pop(oldest_key, None)

    def get(self, scope: str, key: str | None) -> Any | None:
        if not key or not key.strip():
            return None
        compound = f"{scope}:{key.strip()}"
        now = time.monotonic()
        with self._lock:
            self._prune(now)
            item = self._entries.get(compound)
            if item is None:
                return None
            exp, value = item
            if exp <= now:
                self._entries.pop(compound, None)
                return None
            return value

    def set(self, scope: str, key: str | None, value: Any) -> None:
        if not key or not key.strip():
            return
        compound = f"{scope}:{key.strip()}"
        now = time.monotonic()
        with self._lock:
            self._prune(now)
            self._entries[compound] = (now + self._ttl, value)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()


_global_idempotency_store = IdempotencyStore()


def get_idempotency_store() -> IdempotencyStore:
    return _global_idempotency_store
