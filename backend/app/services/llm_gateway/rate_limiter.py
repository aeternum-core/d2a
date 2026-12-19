"""Thread-safe, process-local concurrency semaphores and sliding-window RPM/TPM tracker.

Note: Phase 1 uses in-memory per-worker state. Run a single Uvicorn worker for exact
quota enforcement. Designed behind a clean acquire/release interface so Redis or
another shared store can replace it in a multi-worker phase.
"""

from __future__ import annotations

import threading
import time
from collections import deque
from contextlib import contextmanager
from typing import Iterator


class RateLimitExceededError(RuntimeError):
    """Raised when a model exceeds its local RPM or concurrency cap."""

    def __init__(self, message: str, *, retry_after_s: float = 1.0) -> None:
        super().__init__(message)
        self.retry_after_s = retry_after_s


class RateLimiterRegistry:
    """Manages per-model concurrency caps, sliding-window RPM, and TPM tracking."""

    def __init__(self, window_seconds: float = 60.0) -> None:
        self._lock = threading.Lock()
        self._window = window_seconds
        self._semaphores: dict[str, threading.BoundedSemaphore] = {}
        self._semaphore_caps: dict[str, int] = {}
        self._request_times: dict[str, deque[float]] = {}
        self._token_events: dict[str, deque[tuple[float, int]]] = {}

    def _get_semaphore(self, key: str, max_concurrency: int) -> threading.BoundedSemaphore:
        cap = max(1, max_concurrency)
        if key not in self._semaphores or self._semaphore_caps.get(key) != cap:
            self._semaphores[key] = threading.BoundedSemaphore(cap)
            self._semaphore_caps[key] = cap
        return self._semaphores[key]

    def _prune(self, key: str, now: float) -> None:
        cutoff = now - self._window
        dq = self._request_times.setdefault(key, deque())
        while dq and dq[0] <= cutoff:
            dq.popleft()
        tdq = self._token_events.setdefault(key, deque())
        while tdq and tdq[0][0] <= cutoff:
            tdq.popleft()

    def check_and_reserve(self, key: str, *, rpm_limit: int) -> tuple[bool, float]:
        """Atomically check sliding-window RPM and record a reservation if allowed."""
        now = time.monotonic()
        with self._lock:
            self._prune(key, now)
            dq = self._request_times[key]
            if rpm_limit > 0 and len(dq) >= rpm_limit:
                oldest = dq[0]
                retry_after = max(1.0, round((oldest + self._window) - now, 2))
                return False, retry_after
            dq.append(now)
            return True, 0.0

    def record_tokens(self, key: str, total_tokens: int | None) -> None:
        if total_tokens is None or total_tokens <= 0:
            return
        now = time.monotonic()
        with self._lock:
            self._prune(key, now)
            self._token_events[key].append((now, int(total_tokens)))

    def get_usage_window(self, key: str) -> dict[str, int]:
        now = time.monotonic()
        with self._lock:
            self._prune(key, now)
            rpm_used = len(self._request_times.get(key, ()))
            tpm_used = sum(tok for _, tok in self._token_events.get(key, ()))
            return {"rpm_last_60s": rpm_used, "tpm_last_60s": tpm_used}

    @contextmanager
    def acquire_concurrency(
        self, key: str, *, max_concurrency: int, timeout_s: float = 0.05
    ) -> Iterator[None]:
        """Acquire a concurrency slot non-blockingly (or with brief queue wait)."""
        with self._lock:
            sem = self._get_semaphore(key, max_concurrency)
        acquired = sem.acquire(timeout=max(0.0, timeout_s))
        if not acquired:
            raise RateLimitExceededError(
                f"Concurrency cap ({max_concurrency}) reached for {key}.",
                retry_after_s=1.0,
            )
        try:
            yield
        finally:
            sem.release()
