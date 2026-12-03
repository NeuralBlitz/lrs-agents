"""Readiness probes must describe measured prerequisites, never simulated connectivity."""
import hashlib
import os
import time
import uuid
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from fastapi.testclient import TestClient
from redis.asyncio import Redis

from opencode_lrs_bridge.api.endpoints import IntegrationBridgeAPI
from opencode_lrs_bridge.config.settings import IntegrationBridgeConfig


def test_liveness_does_not_claim_upstream_connections(test_config):
    api = IntegrationBridgeAPI(test_config)
    with TestClient(api.app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["services"] == {"process": "alive"}


def test_readiness_requires_authentication_configuration(test_config):
    test_config.security.enable_auth = True
    test_config.security.api_key_sha256 = None
    test_config.security.jwt_public_key = None
    api = IntegrationBridgeAPI(test_config)
    with TestClient(api.app) as client:
        response = client.get("/ready")
        assert response.status_code == 503
        assert response.json()["services"]["authentication"] == "unavailable"
        assert response.headers["Cache-Control"] == "no-store"
        test_config.security.api_key_sha256 = hashlib.sha256(b"test-only-key").hexdigest()
        response = client.get("/ready")
        assert response.status_code == 200
        assert response.json()["status"] == "ready"
        assert response.json()["services"]["database"] == "not_checked"
        assert response.json()["services"]["lrs_agents"] == "not_checked"
        assert response.json()["services"]["opencode"] == "not_checked"


def test_probes_do_not_consume_local_request_budget(test_config):
    test_config.security.enable_auth = False
    test_config.rate_limit.requests_per_minute = 1
    with TestClient(IntegrationBridgeAPI(test_config).app) as client:
        assert client.get("/ready").status_code == 200
        assert client.get("/health").status_code == 200
        assert client.get("/agents").status_code == 200
        assert client.get("/agents").status_code == 429
        assert client.get("/ready").status_code == 200


def test_redis_readiness_failure_does_not_break_liveness(test_config):
    test_config.security.enable_auth = False
    backend = Mock()
    backend.eval = AsyncMock(side_effect=ConnectionError("unavailable"))
    with TestClient(IntegrationBridgeAPI(test_config, backend).app) as client:
        response = client.get("/ready")
        assert response.status_code == 503
        assert response.json()["services"]["rate_limit"] == "unavailable"
        assert client.get("/health").status_code == 200
        assert client.get("/agents").status_code == 503


def test_redis_readiness_uses_non_admitting_script(test_config):
    test_config.security.enable_auth = False
    backend = Mock()
    backend.eval = AsyncMock(return_value=[0, 0, int(time.time())])
    with TestClient(IntegrationBridgeAPI(test_config, backend).app) as client:
        response = client.get("/ready")
        assert response.status_code == 200
        assert response.json()["services"]["rate_limit"] == "redis"
    assert backend.eval.await_args.args[-2] == "0"


def test_direct_api_constructor_rejects_unimplemented_mtls(test_config):
    test_config.security.enable_mtls = True
    with pytest.raises(ValueError, match="verified transport identity"):
        IntegrationBridgeAPI(test_config)


def test_example_environment_loads_nested_settings():
    path = Path(__file__).resolve().parents[1] / ".env.example"
    config = IntegrationBridgeConfig(_env_file=path)
    assert config.environment == "development"
    assert config.api.host == "127.0.0.1"
    assert config.api.workers == 1
    assert config.api.allowed_origins == ["http://localhost:3000"]
    assert config.rate_limit.backend == "auto"
    assert config.security.enable_auth is True
    assert config.security.api_key_sha256 is None


@pytest.mark.asyncio
async def test_real_redis_readiness_is_non_consuming(test_config):
    url = os.getenv("BRIDGE_TEST_REDIS_URL")
    if not url:
        pytest.skip("Real Redis service not configured")
    test_config.security.enable_auth = False
    test_config.rate_limit.requests_per_minute = 1
    backend = Redis.from_url(url)
    try:
        app = IntegrationBridgeAPI(test_config, backend).app
        transport = httpx.ASGITransport(
            app=app, client=("ci-" + uuid.uuid4().hex, 12345)
        )
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            for _ in range(3):
                assert (await client.get("/ready")).status_code == 200
            assert (await client.get("/agents")).status_code == 200
            assert (await client.get("/agents")).status_code == 429
            assert (await client.get("/ready")).status_code == 200
    finally:
        await backend.aclose()
