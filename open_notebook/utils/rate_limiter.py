"""open_notebook.utils.rate_limiter

Async rate limiting primitives used to prevent exceeding provider limits.

Why this exists:
- Background jobs run concurrently (see SURREAL_COMMANDS_MAX_TASKS).
- Each job may call the same upstream provider (OpenAI/OpenAI-compatible) via
  Esperanto. Without a shared limiter, total request rate can spike and trigger
  HTTP 429 (rate limit) errors.

This module implements a simple *global-in-process* limiter:
- Request-per-minute (RPM) spacing: ensures we don't start requests faster than
  a configured pace.
- Optional max concurrency: caps the number of in-flight upstream requests.

Notes:
- This is process-local. If you run multiple worker processes/containers, you
  still need to set limits per process or move to a distributed limiter.
- RPM pacing is implemented as a minimum interval between request *starts*.
  This matches common provider RPM constraints better than just limiting
  concurrency.
"""

from __future__ import annotations

import asyncio
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import AsyncIterator, Optional


@dataclass(frozen=True)
class RateLimitConfig:
    """Configuration for a limiter.

    rpm:
        Maximum requests per minute. If None, pacing is disabled.
    max_concurrency:
        Maximum number of concurrent in-flight requests. If None, concurrency
        limiting is disabled.
    """

    rpm: Optional[int] = None
    max_concurrency: Optional[int] = None


class AsyncRateLimiter:
    """A small async limiter that supports RPM pacing and concurrency caps."""

    def __init__(self, config: RateLimitConfig):
        self._rpm = config.rpm
        self._min_interval_s: Optional[float]
        if self._rpm and self._rpm > 0:
            self._min_interval_s = 60.0 / float(self._rpm)
        else:
            self._min_interval_s = None

        self._sem: Optional[asyncio.Semaphore]
        if config.max_concurrency and config.max_concurrency > 0:
            self._sem = asyncio.Semaphore(config.max_concurrency)
        else:
            self._sem = None

        # Protects access to _next_allowed_ts.
        self._lock = asyncio.Lock()
        self._next_allowed_ts = 0.0

    async def acquire(self) -> None:
        """Wait until a request is allowed to start."""
        # Concurrency cap first.
        if self._sem is not None:
            await self._sem.acquire()

        # RPM pacing.
        if self._min_interval_s is None:
            return

        try:
            async with self._lock:
                now = time.monotonic()
                wait_s = max(0.0, self._next_allowed_ts - now)
                # Reserve the slot *before* sleeping to avoid stampedes.
                self._next_allowed_ts = max(self._next_allowed_ts, now) + self._min_interval_s
            if wait_s > 0:
                await asyncio.sleep(wait_s)
        except Exception:
            # If pacing fails, release semaphore to avoid deadlocks.
            if self._sem is not None:
                self._sem.release()
            raise

    def release(self) -> None:
        if self._sem is not None:
            self._sem.release()

    @asynccontextmanager
    async def limit(self) -> AsyncIterator[None]:
        await self.acquire()
        try:
            yield
        finally:
            self.release()


async def run_limited(limiter: Optional[AsyncRateLimiter], coro_factory):
    """Run an async callable under the limiter.

    coro_factory should be a 0-arg callable returning an awaitable.
    """

    if limiter is None:
        return await coro_factory()
    async with limiter.limit():
        return await coro_factory()


def _parse_positive_int(value: Optional[str]) -> Optional[int]:
    if value is None:
        return None
    try:
        v = int(value)
    except ValueError:
        return None
    return v if v > 0 else None


def build_limiter_from_env(
    *,
    rpm_env: str,
    concurrency_env: str,
) -> Optional[AsyncRateLimiter]:
    """Create a limiter from env vars.

    Returns None if both values are missing/invalid.
    """

    import os

    rpm = _parse_positive_int(os.environ.get(rpm_env))
    conc = _parse_positive_int(os.environ.get(concurrency_env))

    if rpm is None and conc is None:
        return None

    return AsyncRateLimiter(RateLimitConfig(rpm=rpm, max_concurrency=conc))
