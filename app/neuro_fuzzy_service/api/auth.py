"""JWT authentication and authorization for the Neuro-Fuzzy API.

Production mode validates Keycloak RS256 tokens against the realm JWKS.
Local development can use short-lived HS256 tokens when explicitly enabled.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

import jwt
from fastapi import APIRouter, Depends, Header, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

bearer = HTTPBearer(auto_error=False)
router = APIRouter(prefix="/api/v1/auth", tags=["authentication"])


@dataclass(frozen=True)
class Principal:
    subject: str
    username: str
    roles: tuple[str, ...]
    claims: dict[str, Any]


class DevTokenRequest(BaseModel):
    username: str
    # This endpoint is development-only; never use it as a production login.
    roles: list[str] = ["user"]


def _truthy(name: str, default: str = "false") -> bool:
    return os.getenv(name, default).lower() in {"1", "true", "yes", "on"}


def _keycloak_roles(claims: dict[str, Any]) -> tuple[str, ...]:
    roles: set[str] = set()
    realm_access = claims.get("realm_access") or {}
    roles.update(str(role) for role in realm_access.get("roles", []))
    resource_access = claims.get("resource_access") or {}
    for resource in resource_access.values():
        if isinstance(resource, dict):
            roles.update(str(role) for role in resource.get("roles", []))
    return tuple(sorted(roles))


def _verify_keycloak(token: str) -> dict[str, Any]:
    issuer = os.getenv("KEYCLOAK_ISSUER", "").rstrip("/")
    jwks_url = os.getenv("KEYCLOAK_JWKS_URL", "")
    audience = os.getenv("KEYCLOAK_AUDIENCE", "neuro-fuzzy-api")
    if not issuer or not jwks_url:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Keycloak issuer/JWKS configuration is missing",
        )
    try:
        from jwt import PyJWKClient
        signing_key = PyJWKClient(jwks_url, cache_keys=True).get_signing_key_from_jwt(token)
        return jwt.decode(
            token,
            signing_key.key,
            algorithms=["RS256"],
            audience=audience,
            issuer=issuer,
            options={"require": ["exp", "iat", "sub", "iss"]},
        )
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired Keycloak access token",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


def _verify_local(token: str) -> dict[str, Any]:
    secret = os.getenv("AUTH_SECRET_KEY", "")
    if len(secret) < 32:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="AUTH_SECRET_KEY must contain at least 32 characters",
        )
    try:
        return jwt.decode(
            token, secret, algorithms=["HS256"],
            audience=os.getenv("AUTH_AUDIENCE", "neuro-fuzzy-api"),
            issuer=os.getenv("AUTH_ISSUER", "neuro-fuzzy-local"),
            options={"require": ["exp", "iat", "sub", "iss", "aud"]},
        )
    except jwt.PyJWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or expired access token",
            headers={"WWW-Authenticate": "Bearer"},
        ) from exc


async def get_current_principal(
    credentials: HTTPAuthorizationCredentials | None = Depends(bearer),
    x_user_id: str | None = Header(default=None, alias="X-User-ID"),
) -> Principal:
    """Resolve the caller identity; header identity is allowed only in dev mode."""
    auth_enabled = _truthy("AUTH_ENABLED")
    if not auth_enabled:
        # Backward-compatible local test/development mode, not production auth.
        subject = (x_user_id or "local-user").strip()
        if not subject:
            raise HTTPException(status_code=401, detail="Empty development user identity")
        return Principal(subject, subject, ("user",), {"sub": subject})

    if credentials is None or credentials.scheme.lower() != "bearer":
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Bearer access token required",
            headers={"WWW-Authenticate": "Bearer"},
        )

    provider = os.getenv("AUTH_PROVIDER", "keycloak").lower()
    if provider == "keycloak":
        claims = _verify_keycloak(credentials.credentials)
    elif provider == "local" and _truthy("DEV_AUTH_ENABLED"):
        claims = _verify_local(credentials.credentials)
    else:
        raise HTTPException(status_code=503, detail="Unsupported authentication provider")

    subject = str(claims.get("sub") or "").strip()
    if not subject:
        raise HTTPException(status_code=401, detail="Token has no subject")
    username = str(claims.get("preferred_username") or claims.get("email") or subject)
    roles = _keycloak_roles(claims) if provider == "keycloak" else tuple(claims.get("roles", ["user"]))
    return Principal(subject, username, roles, claims)


def require_roles(*allowed: str):
    async def dependency(principal: Principal = Depends(get_current_principal)) -> Principal:
        if not set(allowed).intersection(principal.roles):
            raise HTTPException(status_code=403, detail="Insufficient permissions")
        return principal
    return dependency


@router.post("/dev-token")
async def create_development_token(request: DevTokenRequest):
    """Issue a local token only when explicitly enabled; never exposed in Keycloak mode."""
    if os.getenv("AUTH_PROVIDER", "").lower() != "local" or not _truthy("DEV_AUTH_ENABLED"):
        raise HTTPException(status_code=404, detail="Not found")
    secret = os.getenv("AUTH_SECRET_KEY", "")
    if len(secret) < 32:
        raise HTTPException(status_code=503, detail="AUTH_SECRET_KEY must contain at least 32 characters")
    now = datetime.now(timezone.utc)
    payload = {
        "sub": request.username,
        "preferred_username": request.username,
        "roles": request.roles,
        "iss": os.getenv("AUTH_ISSUER", "neuro-fuzzy-local"),
        "aud": os.getenv("AUTH_AUDIENCE", "neuro-fuzzy-api"),
        "iat": now,
        "exp": now + timedelta(minutes=15),
    }
    return {"access_token": jwt.encode(payload, secret, algorithm="HS256"), "token_type": "bearer", "expires_in": 900}


@router.get("/me")
async def who_am_i(principal: Principal = Depends(get_current_principal)):
    return {"sub": principal.subject, "username": principal.username, "roles": list(principal.roles)}
