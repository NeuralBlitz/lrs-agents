"""HTTP-level quota and authorization regression coverage."""
import hashlib
import os
import uuid
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi.testclient import TestClient
from redis.asyncio import Redis

from opencode_lrs_bridge.api.endpoints import IntegrationBridgeAPI


def test_http_quota_and_liveness_exemption(test_config):
    test_config.security.enable_auth = False
    test_config.rate_limit.requests_per_minute = 2
    with TestClient(IntegrationBridgeAPI(test_config).app) as client:
        assert client.get("/health").status_code == 200
        first = client.get("/agents")
        second = client.get("/system/info")
        denied = client.get("/agents")
        assert first.status_code == second.status_code == 200
        assert first.headers["X-RateLimit-Remaining"] == "1"
        assert second.headers["X-RateLimit-Remaining"] == "0"
        assert denied.status_code == 429
        assert int(denied.headers["Retry-After"]) >= 1
        assert client.get("/health").status_code == 200


def test_http_backend_failure_is_503(test_config):
    test_config.security.enable_auth = False
    backend = Mock()
    backend.eval = AsyncMock(side_effect=ConnectionError("unavailable"))
    with TestClient(IntegrationBridgeAPI(test_config, backend).app) as client:
        assert client.get("/agents").status_code == 503
        assert client.get("/health").status_code == 200


def test_production_rejects_process_local_budget(test_config):
    test_config.environment = "production"
    test_config.security.enable_auth = True
    test_config.rate_limit.backend = "local"
    with pytest.raises(ValueError, match="requires Redis"):
        IntegrationBridgeAPI(test_config)


def test_production_auto_selects_redis(test_config, monkeypatch):
    test_config.environment = "production"
    test_config.security.enable_auth = True
    backend = Mock()
    factory = Mock(return_value=backend)
    monkeypatch.setattr(Redis, "from_url", factory)
    api = IntegrationBridgeAPI(test_config)
    assert api.rate_limiter.redis is backend
    factory.assert_called_once()


def test_protected_creation_and_system_information(test_config):
    test_config.security.enable_auth = True
    key = "test-only-high-entropy-key-for-permission-regression"
    test_config.security.api_key_sha256 = hashlib.sha256(key.encode()).hexdigest()
    body = {"agent_id": "new-agent", "agent_type": "hybrid", "config": {}, "tools": []}
    api = IntegrationBridgeAPI(test_config)
    with TestClient(api.app) as client:
        assert client.post("/agents", json=body).status_code == 401
        assert client.get("/system/info").status_code == 401
        headers = {"X-API-Key": key}
        assert client.get("/system/info", headers=headers).status_code == 200
        assert client.post("/agents", json=body, headers=headers).status_code == 403
    assert not api.agent_manager.agents


@pytest.mark.asyncio
async def test_http_shared_redis_budget_across_apps(test_config):
    url = os.getenv("BRIDGE_TEST_REDIS_URL")
    if not url:
        pytest.skip("Real Redis service not configured")
    test_config.security.enable_auth = False
    test_config.rate_limit.requests_per_minute = 2
    peer = "ci-" + uuid.uuid4().hex
    a, b = Redis.from_url(url), Redis.from_url(url)
    try:
        app_a = IntegrationBridgeAPI(test_config, a).app
        app_b = IntegrationBridgeAPI(test_config, b).app
        transport_a = httpx.ASGITransport(app=app_a, client=(peer, 12345))
        transport_b = httpx.ASGITransport(app=app_b, client=(peer, 12346))
        async with httpx.AsyncClient(transport=transport_a, base_url="http://test") as c1:
            async with httpx.AsyncClient(transport=transport_b, base_url="http://test") as c2:
                assert (await c1.get("/agents")).status_code == 200
                assert (await c2.get("/agents")).status_code == 200
                assert (await c1.get("/agents")).status_code == 429
                assert (await c2.get("/agents")).status_code == 429
    finally:
        await a.aclose()
        await b.aclose()
