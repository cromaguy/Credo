"""Security, Authentication & Role-Based Access Control (RBAC).

Provides API key authentication, JWT bearer token signing and validation,
and permission enforcement across Admin, Analyst, and Viewer roles.
"""

import base64
import hashlib
import hmac
import json
import logging
import secrets
import time
from typing import Any, Dict, Optional

from fastapi import Depends, Header, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from credo.config import settings

logger = logging.getLogger(__name__)

JWT_SECRET = getattr(settings, "jwt_secret_key", "credo-forensics-production-secret-2026")
JWT_ALGORITHM = "HS256"
TOKEN_EXPIRY_SECONDS = 86400  # 24 hours

ROLE_HIERARCHY = {
    "viewer": 1,
    "analyst": 2,
    "admin": 3,
}

security = HTTPBearer(auto_error=False)


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("utf-8").rstrip("=")


def _b64url_decode(s: str) -> bytes:
    padding = 4 - (len(s) % 4)
    if padding != 4:
        s += "=" * padding
    return base64.urlsafe_b64decode(s)


def create_jwt_token(payload: Dict[str, Any], expires_in: int = TOKEN_EXPIRY_SECONDS) -> str:
    """Signs a JWT token using HS256 without external library requirements."""
    header = {"alg": JWT_ALGORITHM, "typ": "JWT"}
    body = dict(payload)
    body["exp"] = int(time.time()) + expires_in
    body["iat"] = int(time.time())

    h_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    b_bytes = json.dumps(body, separators=(",", ":")).encode("utf-8")

    segment1 = _b64url_encode(h_bytes)
    segment2 = _b64url_encode(b_bytes)
    signing_input = f"{segment1}.{segment2}".encode("utf-8")

    signature = hmac.new(JWT_SECRET.encode("utf-8"), signing_input, hashlib.sha256).digest()
    segment3 = _b64url_encode(signature)

    return f"{segment1}.{segment2}.{segment3}"


def verify_jwt_token(token: str) -> Optional[Dict[str, Any]]:
    """Verifies HS256 JWT signature and returns payload if valid."""
    try:
        parts = token.split(".")
        if len(parts) != 3:
            return None

        segment1, segment2, segment3 = parts
        signing_input = f"{segment1}.{segment2}".encode("utf-8")
        expected_sig = hmac.new(JWT_SECRET.encode("utf-8"), signing_input, hashlib.sha256).digest()
        actual_sig = _b64url_decode(segment3)

        if not hmac.compare_digest(expected_sig, actual_sig):
            return None

        payload_bytes = _b64url_decode(segment2)
        payload = json.loads(payload_bytes.decode("utf-8"))

        if int(payload.get("exp", 0)) < time.time():
            return None

        return payload
    except Exception as e:
        logger.debug("JWT verification failed: %s", e)
        return None


def generate_api_key(prefix: str = "crd_live_") -> str:
    """Generates a secure 32-byte cryptographic API key."""
    return f"{prefix}{secrets.token_hex(24)}"


class AuthenticatedUser:
    """Represents an authenticated principal in Credo."""

    def __init__(self, username: str, role: str = "analyst", auth_method: str = "jwt"):
        self.username = username
        self.role = role.lower()
        self.auth_method = auth_method

    def has_role(self, required_role: str) -> bool:
        user_level = ROLE_HIERARCHY.get(self.role, 0)
        req_level = ROLE_HIERARCHY.get(required_role.lower(), 99)
        return user_level >= req_level


async def get_current_user(
    auth: Optional[HTTPAuthorizationCredentials] = Depends(security),
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
) -> AuthenticatedUser:
    """FastAPI dependency for authenticating requests via Bearer JWT or X-API-Key."""
    configured_api_key = getattr(settings, "credo_api_key", None)
    if x_api_key:
        if configured_api_key and hmac.compare_digest(x_api_key, configured_api_key):
            return AuthenticatedUser(
                username="service_account", role="admin", auth_method="api_key"
            )
        from .database import get_db_manager

        with get_db_manager()._get_connection() as conn:
            cursor = conn.execute(
                "SELECT username, role FROM users WHERE api_key = ?", (x_api_key,)
            )
            row = cursor.fetchone()
            if row:
                return AuthenticatedUser(
                    username=row["username"], role=row["role"], auth_method="api_key"
                )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired API Key",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    if auth and auth.credentials:
        payload = verify_jwt_token(auth.credentials)
        if payload:
            return AuthenticatedUser(
                username=payload.get("sub", "anonymous"),
                role=payload.get("role", "analyst"),
                auth_method="jwt",
            )
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid, tampered, or expired Bearer token",
            headers={"WWW-Authenticate": "Bearer"},
        )

    env_mode = getattr(settings, "credo_env", "development")
    if env_mode == "development":
        return AuthenticatedUser(username="local_dev_user", role="admin", auth_method="dev_bypass")

    raise HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Authentication required. Provide Authorization: Bearer <token> or X-API-Key.",
        headers={"WWW-Authenticate": "Bearer"},
    )


def require_role(min_role: str):
    """Dependency factory checking that the current user has at least min_role."""

    async def role_checker(
        user: AuthenticatedUser = Depends(get_current_user),
    ) -> AuthenticatedUser:
        if not user.has_role(min_role):
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Insufficient permissions. Required role: '{min_role}', current role: '{user.role}'.",
            )
        return user

    return role_checker
