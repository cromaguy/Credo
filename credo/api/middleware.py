"""HTTP protections: configurable CORS origins and a per-client request limiter.

The API has no authentication, so the cheapest useful hardening is to stop a browser
on another site from reading responses and to stop one client from flooding the
worker pool. Both are configured through settings and both default to behaviour that
keeps local development working.

The limiter is deliberately dependency-free and in-process. It is a fixed-window
counter: across a window boundary a client can briefly send up to twice the limit,
which is acceptable for a local forensics tool whose goal is to blunt accidental
floods rather than to meter exact usage.
"""

import json
import time
from collections.abc import Callable

from starlette.types import ASGIApp, Receive, Scope, Send

DEFAULT_LIMITED_PREFIX = "/api/v1/"
MAX_TRACKED_CLIENTS = 10_000


def parse_allowed_origins(raw: str | None) -> list[str]:
    """Splits a comma-separated origin list; ``*`` keeps the historical wildcard."""
    entries = (entry.strip() for entry in (raw or "").split(","))
    return [entry for entry in entries if entry]


class RateLimiter:
    """Fixed-window request counter keyed by client identity."""

    def __init__(
        self,
        max_requests: int,
        window_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ):
        self.max_requests = max(0, int(max_requests))
        self.window_seconds = max(1.0, float(window_seconds))
        self._clock = clock
        self._buckets: dict[str, tuple[float, int]] = {}

    @property
    def enabled(self) -> bool:
        return self.max_requests > 0

    def allow(self, key: str) -> tuple[bool, float]:
        """Records one hit and returns ``(allowed, retry_after_seconds)``."""
        if not self.enabled:
            return True, 0.0

        now = self._clock()
        if len(self._buckets) > MAX_TRACKED_CLIENTS:
            # Drop finished windows so a busy or proxied deployment cannot grow this
            # map without bound. Cheaper than a timer and only runs when large.
            self._buckets = {
                client: bucket
                for client, bucket in self._buckets.items()
                if now - bucket[0] < self.window_seconds
            }

        started, count = self._buckets.get(key, (now, 0))
        if now - started >= self.window_seconds:
            started, count = now, 0
        count += 1
        self._buckets[key] = (started, count)

        if count > self.max_requests:
            return False, max(1.0, self.window_seconds - (now - started))
        return True, 0.0


class RateLimitMiddleware:
    """Rejects excess ``/api/v1/*`` requests with ``429`` and ``Retry-After``.

    A pure ASGI middleware is used instead of ``BaseHTTPMiddleware`` so event-stream
    responses are never buffered or wrapped by the limiter.
    """

    def __init__(
        self,
        app: ASGIApp,
        limiter: RateLimiter,
        limited_prefix: str = DEFAULT_LIMITED_PREFIX,
    ):
        self.app = app
        self.limiter = limiter
        self.limited_prefix = limited_prefix

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or not self.limiter.enabled:
            await self.app(scope, receive, send)
            return

        if not str(scope.get("path", "")).startswith(self.limited_prefix):
            await self.app(scope, receive, send)
            return

        client = scope.get("client")
        key = client[0] if client else "unknown"
        allowed, retry_after = self.limiter.allow(key)
        if allowed:
            await self.app(scope, receive, send)
            return

        body = json.dumps(
            {
                "detail": (
                    "Rate limit exceeded. Retry later or raise RATE_LIMIT_REQUESTS "
                    "(0 disables the limit)."
                ),
                "retry_after_seconds": round(retry_after, 1),
            }
        ).encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 429,
                "headers": [
                    (b"content-type", b"application/json"),
                    (b"retry-after", str(int(retry_after)).encode("ascii")),
                ],
            }
        )
        await send({"type": "http.response.body", "body": body})
