"""Rate budget regression tests, including a real Redis concurrency contract."""
import asyncio
import os
import uuid
from unittest.mock import AsyncMock, Mock

import pytest
from redis.asyncio import Redis
from starlette.requests import Request

from opencode_lrs_bridge.auth import security
from opencode_lrs_bridge.auth.security import RateLimiter, SecurityMiddleware


@pytest.mark.asyncio
async def test_local_limit_above_previous_queue_capacity(test_config):
    test_config.rate_limit.requests_per_minute = 1002
    limiter = RateLimiter(test_config)
    decisions = await asyncio.gather(
        *(limiter.is_allowed("one-client") for _ in range(1010))
    )
    assert sum(allowed for allowed, _ in decisions) == 1002
    assert (await limiter.get_rate_limit_status("one-client"))["remaining"] == 0


@pytest.mark.asyncio
async def test_local_window_boundary_and_read_only_status(test_config, monkeypatch):
    test_config.rate_limit.requests_per_minute = 2
    now = [10.0]
    monkeypatch.setattr(security.time, "monotonic", lambda: now[0])
    limiter = RateLimiter(test_config)
    assert (await limiter.is_allowed("one"))[0]
    assert (await limiter.is_allowed("one"))[0]
    assert not (await limiter.is_allowed("one"))[0]
    assert (await limiter.get_rate_limit_status("one"))["used"] == 2
    now[0] += 60
    assert (await limiter.get_rate_limit_status("one"))["used"] == 0
    assert (await limiter.is_allowed("one"))[0]


@pytest.mark.asyncio
async def test_local_capacity_denies_new_identities_without_evicting_active_budget(test_config):
    test_config.rate_limit.requests_per_minute = 1
    limiter = RateLimiter(test_config)
    limiter.max_local_clients = 1
    assert (await limiter.is_allowed("first"))[0]
    allowed, info = await limiter.is_allowed("second")
    assert not allowed
    assert info["error"] == "rate_limit_unavailable"
    assert not (await limiter.is_allowed("first"))[0]


@pytest.mark.asyncio
async def test_redis_failure_denies_admission_and_reports_unavailable(test_config):
    redis = Mock()
    redis.eval = AsyncMock(side_effect=ConnectionError("backend unavailable"))
    limiter = RateLimiter(test_config, redis)
    allowed, info = await limiter.is_allowed("client")
    assert not allowed
    assert info["remaining"] == 0
    assert info["error"] == "rate_limit_unavailable"
    assert (await limiter.get_rate_limit_status("client"))["used"] is None


@pytest.mark.asyncio
async def test_security_middleware_ignores_untrusted_identity_headers(test_config):
    middleware = SecurityMiddleware(test_config)
    request = Request({
        "type": "http",
        "method": "GET",
        "path": "/agents",
        "headers": [
            (b"x-forwarded-for", b"192.0.2.50"),
            (b"x-api-key", b"arbitrary-identity"),
            (b"user-agent", b"test-client/1.0"),
        ],
        "client": ("192.0.2.10", 12345),
    })
    identity = middleware._extract_client_info(request)
    assert identity.client_id == "ip:192.0.2.10"
    assert identity.ip_address == "192.0.2.10"
    allowed, info = await middleware.validate_request(request)
    assert allowed and info["allowed"]
    middleware.rate_limiter.is_allowed = AsyncMock(side_effect=RuntimeError("failure"))
    allowed, info = await middleware.validate_request(request)
    assert not allowed and not info["allowed"]


@pytest.mark.asyncio
async def test_real_redis_admission_across_workers(test_config):
    url = os.getenv("BRIDGE_TEST_REDIS_URL")
    if not url:
        pytest.skip("Real Redis service not configured")
    test_config.rate_limit.requests_per_minute = 13
    client_a = Redis.from_url(url)
    client_b = Redis.from_url(url)
    identity = "ci-" + uuid.uuid4().hex
    try:
        a = RateLimiter(test_config, client_a)
        b = RateLimiter(test_config, client_b)
        decisions = await asyncio.gather(
            *((a if i % 2 else b).is_allowed(identity) for i in range(100))
        )
        assert sum(allowed for allowed, _ in decisions) == 13
        assert (await a.get_rate_limit_status(identity))["used"] == 13
        assert (await b.get_rate_limit_status(identity))["remaining"] == 0
        assert (await a.get_rate_limit_status(identity))["used"] == 13
    finally:
        await client_a.aclose()
        await client_b.aclose()
