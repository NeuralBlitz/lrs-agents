"""Regression coverage for the bridge authentication trust boundary."""

from datetime import datetime, timedelta, timezone
from unittest.mock import AsyncMock, Mock

import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi import WebSocketDisconnect
from fastapi.testclient import TestClient
from jose import jwt

from opencode_lrs_bridge.api.endpoints import IntegrationBridgeAPI
from opencode_lrs_bridge.auth.middleware import (
    AuthenticationError,
    AuthenticationMiddleware,
    AuthorizationError,
    TokenManager,
)
from opencode_lrs_bridge.websocket.manager import WebSocketBridge


@pytest.fixture(scope="module")
def rsa_keys():
    private = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    private_pem = private.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    ).decode()
    public_pem = private.public_key().public_bytes(
        serialization.Encoding.PEM,
        serialization.PublicFormat.SubjectPublicKeyInfo,
    ).decode()
    return private_pem, public_pem


@pytest.fixture
def jwt_config(test_config, rsa_keys):
    test_config.security.enable_auth = True
    test_config.security.enable_mtls = False
    test_config.security.jwt_algorithm = "RS256"
    test_config.security.jwt_public_key = rsa_keys[1]
    test_config.security.jwt_private_key = None
    test_config.security.jwt_issuer = "https://issuer.example.test"
    test_config.security.jwt_audience = "integration-bridge-test"
    return test_config


def claims(config):
    return {
        "iss": config.security.jwt_issuer,
        "aud": config.security.jwt_audience,
        "exp": int((datetime.now(timezone.utc) + timedelta(minutes=5)).timestamp()),
        "type": "access",
        "user_id": "test-reader",
        "permissions": ["read_state"],
    }


def signed(config, rsa_keys, **overrides):
    payload = claims(config)
    payload.update(overrides)
    return jwt.encode(payload, rsa_keys[0], algorithm="RS256")


def test_real_signed_access_token_reaches_read_endpoint(jwt_config, rsa_keys):
    api = IntegrationBridgeAPI(jwt_config)
    client = TestClient(api.app)
    response = client.get(
        "/agents",
        headers={"Authorization": "Bearer " + signed(jwt_config, rsa_keys)},
    )
    assert response.status_code == 200


@pytest.mark.parametrize(
    "overrides",
    [
        {"iss": "https://untrusted.example.test"},
        {"aud": "other-service"},
        {"exp": 1},
        {"exp": None},
        {"type": "refresh"},
        {"user_id": ""},
        {"permissions": "system_admin"},
        {"permissions": [42]},
    ],
)
def test_rejects_invalid_signed_access_claims(jwt_config, rsa_keys, overrides):
    client = TestClient(IntegrationBridgeAPI(jwt_config).app)
    token = signed(jwt_config, rsa_keys, **overrides)
    response = client.get("/agents", headers={"Authorization": "Bearer " + token})
    assert response.status_code == 401


def test_rejects_missing_expiry_and_wrong_signing_algorithm(jwt_config, rsa_keys):
    manager = TokenManager(jwt_config)
    payload = claims(jwt_config)
    payload.pop("exp")
    no_exp = jwt.encode(payload, rsa_keys[0], algorithm="RS256")
    with pytest.raises(AuthenticationError):
        manager.verify_token(no_exp)

    symmetric = jwt.encode(claims(jwt_config), "test-only-secret", algorithm="HS256")
    with pytest.raises(AuthenticationError):
        manager.verify_token(symmetric)


def test_rejects_token_from_untrusted_rsa_key(jwt_config, rsa_keys):
    other = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    other_pem = other.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    token = jwt.encode(claims(jwt_config), other_pem, algorithm="RS256")
    with pytest.raises(AuthenticationError):
        TokenManager(jwt_config).verify_token(token)


def test_missing_verifier_does_not_fall_back_to_oauth_secret(jwt_config, rsa_keys):
    token = signed(jwt_config, rsa_keys)
    jwt_config.security.jwt_public_key = None
    with pytest.raises(AuthenticationError, match="not configured"):
        TokenManager(jwt_config).verify_token(token)


def test_local_signing_requires_separate_matching_private_key(jwt_config, rsa_keys):
    manager = TokenManager(jwt_config)
    identity = {"user_id": "test-reader", "permissions": ["read_state"]}
    with pytest.raises(AuthenticationError, match="signing is not configured"):
        manager.create_access_token(identity)

    jwt_config.security.jwt_private_key = rsa_keys[0]
    token = manager.create_access_token(identity)
    result = manager.verify_token(token)
    assert result["user_id"] == "test-reader"
    assert result["type"] == "access"
    assert result["permissions"] == ["read_state"]


def test_agent_policy_fails_closed_when_no_grant_exists(jwt_config):
    auth = AuthenticationMiddleware(jwt_config)
    with pytest.raises(AuthorizationError):
        auth.authorize_action(
            {"user_id": "test-reader", "permissions": []},
            "read_state",
            "some-agent",
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("token", [None, "not-a-jwt"])
async def test_websocket_rejects_missing_or_invalid_token(jwt_config, token):
    bridge = WebSocketBridge(jwt_config)
    socket = Mock()
    socket.close = AsyncMock()
    bridge.connection_manager.connect = AsyncMock()
    await bridge.handle_websocket_connection(socket, "rejected", token)
    socket.close.assert_awaited_once_with(code=1008)
    bridge.connection_manager.connect.assert_not_awaited()


@pytest.mark.asyncio
async def test_websocket_uses_verified_identity_and_denies_tool_scope(jwt_config, rsa_keys):
    bridge = WebSocketBridge(jwt_config)
    socket = Mock()
    socket.close = AsyncMock()
    socket.receive_text = AsyncMock(
        side_effect=['{"type":"execute_tool","data":{}}', WebSocketDisconnect()]
    )
    bridge.connection_manager.connect = AsyncMock(return_value=True)
    bridge.connection_manager.disconnect = AsyncMock()
    bridge.connection_manager.send_message = AsyncMock()
    bridge.event_processor.process_message = AsyncMock()
    token = signed(jwt_config, rsa_keys)

    await bridge.handle_websocket_connection(socket, "reader", token)

    identity = bridge.connection_manager.connect.await_args.args[2]
    assert identity["user_id"] == "test-reader"
    bridge.event_processor.process_message.assert_not_awaited()
    bridge.connection_manager.send_message.assert_awaited_once_with(
        "reader", {"type": "error", "data": {"error": "Insufficient permissions"}}
    )
    bridge.connection_manager.disconnect.assert_awaited_once_with("reader")


@pytest.mark.parametrize("bad", [{"exp": True}, {"exp": "9999999999"}, {"nbf": False}, {"iat": "1"}])
def test_strict_numeric_dates(jwt_config, rsa_keys, bad):
    with pytest.raises(AuthenticationError):
        TokenManager(jwt_config).verify_token(signed(jwt_config, rsa_keys, **bad))

def test_expiration_at_current_second_is_rejected(jwt_config, rsa_keys):
    token = signed(jwt_config, rsa_keys, exp=int(datetime.now(timezone.utc).timestamp()))
    with pytest.raises(AuthenticationError):
        TokenManager(jwt_config).verify_token(token)
