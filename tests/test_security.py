"""CORS allowlisting and per-client rate limiting."""

import pytest
from fastapi.middleware.cors import CORSMiddleware
from fastapi.testclient import TestClient
from starlette.applications import Starlette
from starlette.responses import JSONResponse
from starlette.routing import Route

from credo.api.app import app
from credo.api.middleware import RateLimiter, RateLimitMiddleware, parse_allowed_origins
from credo.config import settings


def _rate_limited_client(limiter: RateLimiter) -> TestClient:
    async def ok(_request):
        return JSONResponse({"ok": True})

    test_app = Starlette(routes=[Route("/api/v1/ping", ok), Route("/health", ok)])
    test_app.add_middleware(RateLimitMiddleware, limiter=limiter)
    return TestClient(test_app)


def _cors_client(origins: list[str]) -> TestClient:
    async def ok(_request):
        return JSONResponse({"ok": True})

    test_app = Starlette(routes=[Route("/api/v1/ping", ok)])
    test_app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    return TestClient(test_app)


def test_parse_allowed_origins_handles_wildcard_spaces_and_blanks():
    assert parse_allowed_origins("*") == ["*"]
    assert parse_allowed_origins(" http://a:5173 , ,http://b ") == ["http://a:5173", "http://b"]
    assert parse_allowed_origins("") == []
    assert parse_allowed_origins(None) == []


def test_limiter_allows_up_to_the_budget_then_returns_429_with_retry_after():
    clock = [1000.0]
    limiter = RateLimiter(2, 60, clock=lambda: clock[0])
    client = _rate_limited_client(limiter)

    assert client.get("/api/v1/ping").status_code == 200
    assert client.get("/api/v1/ping").status_code == 200

    blocked = client.get("/api/v1/ping")

    assert blocked.status_code == 429
    assert float(blocked.headers["retry-after"]) >= 1
    assert "RATE_LIMIT_REQUESTS" in blocked.json()["detail"]
    assert blocked.json()["retry_after_seconds"] >= 1


def test_limiter_window_rolls_over():
    clock = [1000.0]
    limiter = RateLimiter(1, 60, clock=lambda: clock[0])
    client = _rate_limited_client(limiter)

    assert client.get("/api/v1/ping").status_code == 200
    assert client.get("/api/v1/ping").status_code == 429

    clock[0] += 61.0

    assert client.get("/api/v1/ping").status_code == 200


def test_limiter_counts_clients_separately():
    limiter = RateLimiter(1, 60, clock=lambda: 500.0)

    assert limiter.allow("10.0.0.1") == (True, 0.0)
    assert limiter.allow("10.0.0.1")[0] is False
    assert limiter.allow("10.0.0.2") == (True, 0.0)


def test_non_api_paths_are_exempt_and_zero_disables_the_limit():
    client = _rate_limited_client(RateLimiter(1, 60, clock=lambda: 500.0))
    for _ in range(3):
        assert client.get("/health").status_code == 200

    unlimited = _rate_limited_client(RateLimiter(0, 60))
    for _ in range(5):
        assert unlimited.get("/api/v1/ping").status_code == 200


def test_cors_allowlist_permits_only_configured_origins():
    client = _cors_client(["http://localhost:5173"])
    preflight = {"Access-Control-Request-Method": "GET"}

    allowed = client.options(
        "/api/v1/ping", headers={"Origin": "http://localhost:5173", **preflight}
    )
    denied = client.options("/api/v1/ping", headers={"Origin": "https://evil.example", **preflight})

    assert allowed.status_code == 200
    assert allowed.headers["access-control-allow-origin"] == "http://localhost:5173"
    assert denied.headers.get("access-control-allow-origin") is None


@pytest.mark.skipif(
    "*" in parse_allowed_origins(settings.cors_allow_origins),
    reason="CORS_ALLOW_ORIGINS is set to '*' in this environment",
)
def test_running_app_rejects_unlisted_origins():
    response = TestClient(app).options(
        "/api/v1/system/status",
        headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "GET"},
    )

    assert response.headers.get("access-control-allow-origin") is None
