"""
Authentication and authorization layer for opencode ↔ LRS-Agents integration.
"""

import asyncio
import ssl
import hashlib
import hmac
from typing import Optional, Dict, Any, List
from datetime import datetime, timedelta, timezone
from cryptography.exceptions import UnsupportedAlgorithm
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from jose import JWTError, jwt
from passlib.context import CryptContext
from fastapi import HTTPException, Security, status, Depends, Request
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
import httpx
import structlog

from ..config.settings import IntegrationBridgeConfig
from ..models.schemas import AgentState

logger = structlog.get_logger(__name__)


class AuthenticationError(Exception):
    """Authentication error."""

    pass


class AuthorizationError(Exception):
    """Authorization error."""

    pass


class TokenManager:
    """JWT token management."""

    def __init__(self, config: IntegrationBridgeConfig):
        self.config = config
        self.algorithm = config.security.jwt_algorithm
        self.access_token_expire_minutes = 30
        self.refresh_token_expire_days = 7

    def _verification_key(self) -> rsa.RSAPublicKey:
        """Require a trusted RSA public key and explicit issuer/audience."""
        security = self.config.security
        if (
            self.algorithm != "RS256"
            or not security.jwt_public_key
            or not security.jwt_issuer
            or not security.jwt_audience
        ):
            raise AuthenticationError("JWT verification is not configured")
        try:
            key = serialization.load_pem_public_key(
                security.jwt_public_key.encode("utf-8")
            )
        except (ValueError, TypeError, UnsupportedAlgorithm) as exc:
            raise AuthenticationError("Invalid JWT verification key") from exc
        if not isinstance(key, rsa.RSAPublicKey) or key.key_size < 2048:
            raise AuthenticationError("JWT verification requires an RSA key of at least 2048 bits")
        return key

    def _sign_token(
        self, data: Dict[str, Any], token_type: str, lifetime: timedelta
    ) -> str:
        """Sign only with an explicitly configured, matching RSA private key."""
        public_key = self._verification_key()
        security = self.config.security
        if not security.jwt_private_key:
            raise AuthenticationError("JWT signing is not configured")
        try:
            private_key = serialization.load_pem_private_key(
                security.jwt_private_key.encode("utf-8"), password=None
            )
        except (ValueError, TypeError, UnsupportedAlgorithm) as exc:
            raise AuthenticationError("Invalid JWT signing key") from exc
        if (
            not isinstance(private_key, rsa.RSAPrivateKey)
            or private_key.public_key().public_numbers() != public_key.public_numbers()
        ):
            raise AuthenticationError("JWT signing key does not match verification key")
        claims = dict(data)
        claims.update({
            "iss": security.jwt_issuer,
            "aud": security.jwt_audience,
            "exp": datetime.now(timezone.utc) + lifetime,
            "type": token_type,
        })
        return jwt.encode(claims, security.jwt_private_key, algorithm="RS256")

    def create_access_token(
        self, data: Dict[str, Any], expires_delta: Optional[timedelta] = None
    ) -> str:
        """Create an access token using configured signing material."""
        lifetime = (
            expires_delta if expires_delta is not None
            else timedelta(minutes=self.access_token_expire_minutes)
        )
        return self._sign_token(data, "access", lifetime)

    def create_refresh_token(self, data: Dict[str, Any]) -> str:
        """Create a refresh token using configured signing material."""
        return self._sign_token(
            data, "refresh", timedelta(days=self.refresh_token_expire_days)
        )

    def verify_token(self, token: str) -> Dict[str, Any]:
        """Verify signature, expiry, issuer and audience using only the trusted public key."""
        self._verification_key()
        security = self.config.security
        try:
            payload = jwt.decode(
                token, security.jwt_public_key, algorithms=["RS256"],
                issuer=security.jwt_issuer, audience=security.jwt_audience,
                options={"require_exp": True, "require_iss": True, "require_aud": True},
            )
        except (JWTError, ValueError, TypeError, OverflowError) as exc:
            logger.warning("JWT verification failed")
            raise AuthenticationError("Invalid token") from exc
        expiry = payload.get("exp")
        if type(expiry) is not int or expiry <= datetime.now(timezone.utc).timestamp():
            raise AuthenticationError("Invalid or expired token")
        for name in ("nbf", "iat"):
            if name in payload and type(payload[name]) is not int:
                raise AuthenticationError("Invalid token time claim")
        return payload


class OAuth2Client:
    """OAuth2 client for token exchange with opencode."""

    def __init__(self, config: IntegrationBridgeConfig):
        self.config = config
        self.client_id = config.security.oauth_client_id
        self.client_secret = config.security.oauth_client_secret
        self.token_url = f"{config.security.oauth_provider_url}/token"
        self.authorize_url = f"{config.security.oauth_provider_url}/authorize"

    async def exchange_code_for_tokens(
        self, code: str, redirect_uri: str
    ) -> Dict[str, str]:
        """Exchange authorization code for tokens."""
        data = {
            "grant_type": "authorization_code",
            "client_id": self.client_id,
            "client_secret": self.client_secret,
            "code": code,
            "redirect_uri": redirect_uri,
        }

        async with httpx.AsyncClient() as client:
            response = await client.post(self.token_url, data=data)

        if response.status_code != 200:
            raise AuthenticationError("Failed to exchange code for tokens")

        return response.json()

    async def refresh_access_token(self, refresh_token: str) -> Dict[str, str]:
        """Refresh access token using refresh token."""
        data = {
            "grant_type": "refresh_token",
            "client_id": self.client_id,
            "client_secret": self.client_secret,
            "refresh_token": refresh_token,
        }

        async with httpx.AsyncClient() as client:
            response = await client.post(self.token_url, data=data)

        if response.status_code != 200:
            raise AuthenticationError("Failed to refresh access token")

        return response.json()


class PermissionManager:
    """Permission management for agents and users."""

    def __init__(self):
        self.permissions = {
            "read_state": ["read_agent_state", "read_precision_data"],
            "write_state": ["write_agent_state", "update_config"],
            "execute_tools": ["execute_tools", "read_tools"],
            "manage_agents": ["create_agents", "delete_agents", "control_agents"],
            "system_admin": ["all"],
        }

    def has_permission(
        self, user_permissions: List[str], required_permission: str
    ) -> bool:
        """Check if user has required permission."""
        if "system_admin" in user_permissions:
            return True

        # Scope-group names (read_state, write_state, etc.) are valid
        # first-class permissions, alongside their concrete action aliases.
        if required_permission in user_permissions:
            return True

        for perm in user_permissions:
            if perm in self.permissions.get(required_permission, []):
                return True
        return False

    def get_agent_permissions(self, agent_id: str, user_id: str) -> List[str]:
        """Get permissions for a specific agent."""
        # No trusted per-agent policy store is wired yet. Never invent grants.
        return []

    def get_user_permissions(self, user_id: str) -> List[str]:
        """Get permissions for a specific user."""
        # No trusted user policy store is wired yet.
        return []


class MTLSValidator:
    """mTLS certificate validation for enterprise security."""

    def __init__(self, config: IntegrationBridgeConfig):
        self.config = config
        self.enabled = config.security.enable_mtls

    def validate_client_certificate(self, request: Request) -> bool:
        """Validate client TLS certificate."""
        if not self.enabled:
            return True

        # Standard ASGI requests do not supply a verified peer certificate.
        # Until a trusted transport identity adapter exists, deny rather than
        # trusting client-provided headers or a simulated certificate check.
        raise AuthenticationError("Verified mTLS identity is unavailable")


class AuthenticationMiddleware:
    """Authentication middleware for the integration bridge."""

    def __init__(self, config: IntegrationBridgeConfig):
        self.config = config
        self.token_manager = TokenManager(config)
        self.oauth_client = OAuth2Client(config)
        self.permission_manager = PermissionManager()
        self.mtls_validator = MTLSValidator(config)
        self.security = HTTPBearer(auto_error=False)

    async def authenticate_request(self, request: Request) -> Dict[str, Any]:
        """Authenticate incoming request from the actual request headers."""
        # Validate mTLS even when application-level authentication is disabled.
        self.mtls_validator.validate_client_certificate(request)

        if not self.config.security.enable_auth:
            if self.config.environment.lower() == "production":
                raise AuthenticationError("Production requires authentication")
            return {"user_id": "anonymous", "permissions": ["system_admin"]}

        # Resolve the bearer token explicitly because this method is invoked
        # from a dependency helper rather than registered as a FastAPI dependency.
        credentials = await self.security(request)

        # Check for JWT token
        if credentials and credentials.scheme == "Bearer":
            return await self._authenticate_jwt(credentials.credentials)

        # Check for API key in headers
        api_key = request.headers.get("X-API-Key")
        if api_key:
            return await self._authenticate_api_key(api_key)

        raise AuthenticationError("No valid authentication provided")

    async def _authenticate_jwt(self, token: str) -> Dict[str, Any]:
        """Authenticate an access token and validate identity/permission claims."""
        payload = self.token_manager.verify_token(token)
        if payload.get("type") != "access":
            raise AuthenticationError("Invalid token type")
        user_id = payload.get("user_id")
        permissions = payload.get("permissions")
        if (
            not isinstance(user_id, str) or not user_id.strip()
            or not isinstance(permissions, list)
            or not all(isinstance(permission, str) and permission for permission in permissions)
        ):
            raise AuthenticationError("Invalid token identity or permissions")
        return payload

    async def _authenticate_api_key(self, api_key: str) -> Dict[str, Any]:
        """Authenticate using API key."""
        # Reject every key unless a digest was explicitly provisioned.
        # Never accept static credentials embedded in source code.
        expected_digest = self.config.security.api_key_sha256
        if not expected_digest:
            raise AuthenticationError("API key authentication is not configured")

        provided_digest = hashlib.sha256(api_key.encode("utf-8")).hexdigest()
        if not hmac.compare_digest(provided_digest, expected_digest.lower()):
            raise AuthenticationError("Invalid API key")

        return {"user_id": "api-user", "permissions": ["read_state", "write_state"]}

    def authorize_action(
        self,
        user_info: Dict[str, Any],
        required_permission: str,
        agent_id: Optional[str] = None,
    ) -> bool:
        """Authorize user action."""
        user_id = user_info.get("user_id")
        user_permissions = user_info.get("permissions", [])

        # Check system permissions
        if self.permission_manager.has_permission(
            user_permissions, required_permission
        ):
            return True

        # Check agent-specific permissions
        if agent_id:
            agent_permissions = self.permission_manager.get_agent_permissions(
                agent_id, user_id
            )
            if self.permission_manager.has_permission(
                agent_permissions, required_permission
            ):
                return True

        raise AuthorizationError("Insufficient permissions")


def get_auth_middleware(request: Request) -> AuthenticationMiddleware:
    """Resolve the single configured middleware instance from application state."""
    return request.app.state.auth_middleware


def get_current_user():
    """FastAPI dependency to get current authenticated user."""

    async def dependency(request: Request):
        auth_middleware = get_auth_middleware(request)
        return await auth_middleware.authenticate_request(request)

    return dependency


def require_permission(permission: str, agent_id: Optional[str] = None):
    """FastAPI dependency to require specific permission."""

    async def dependency(request: Request):
        auth_middleware = get_auth_middleware(request)
        current_user = await auth_middleware.authenticate_request(request)
        auth_middleware.authorize_action(current_user, permission, agent_id)
        return current_user

    return dependency


class SessionManager:
    """Session management for WebSocket connections."""

    def __init__(self, config: IntegrationBridgeConfig):
        self.config = config
        self.sessions: Dict[str, Dict[str, Any]] = {}

    def create_session(self, session_id: str, user_info: Dict[str, Any]) -> str:
        """Create new session."""
        session_token = self.token_manager.create_access_token(
            {
                "session_id": session_id,
                "user_id": user_info.get("user_id"),
                "type": "session",
            }
        )

        self.sessions[session_id] = {
            "user_info": user_info,
            "created_at": datetime.utcnow(),
            "last_activity": datetime.utcnow(),
            "websocket_connections": [],
        }

        return session_token

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Get session information."""
        return self.sessions.get(session_id)

    def update_session_activity(self, session_id: str):
        """Update session last activity."""
        if session_id in self.sessions:
            self.sessions[session_id]["last_activity"] = datetime.utcnow()

    def cleanup_expired_sessions(self):
        """Clean up expired sessions."""
        current_time = datetime.utcnow()
        expired_sessions = []

        for session_id, session_data in self.sessions.items():
            last_activity = session_data.get("last_activity", current_time)
            if current_time - last_activity > timedelta(hours=24):
                expired_sessions.append(session_id)

        for session_id in expired_sessions:
            del self.sessions[session_id]
            logger.info("Cleaned up expired session", session_id=session_id)
