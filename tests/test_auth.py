from __future__ import annotations

import os

import pytest
from fastapi.testclient import TestClient

from app.neuro_fuzzy_service.api.app import app


@pytest.fixture()
def auth_client(monkeypatch):
    monkeypatch.setenv("AUTH_ENABLED", "true")
    monkeypatch.setenv("AUTH_PROVIDER", "local")
    monkeypatch.setenv("DEV_AUTH_ENABLED", "true")
    monkeypatch.setenv("AUTH_SECRET_KEY", "test-secret-key-with-at-least-32-characters")
    monkeypatch.setenv("AUTH_ISSUER", "neuro-fuzzy-local")
    monkeypatch.setenv("AUTH_AUDIENCE", "neuro-fuzzy-api")
    with TestClient(app) as client:
        yield client


def issue_token(client, username="alice", roles=None):
    response = client.post(
        "/api/v1/auth/dev-token",
        json={"username": username, "roles": roles or ["user"]},
    )
    assert response.status_code == 200
    return response.json()["access_token"]


def test_protected_endpoint_rejects_missing_bearer_token(auth_client):
    response = auth_client.get("/api/v1/admin/diagnostics")
    assert response.status_code == 401


def test_local_development_token_authenticates_user(auth_client):
    token = issue_token(auth_client, "alice")
    response = auth_client.get(
        "/api/v1/auth/me", headers={"Authorization": f"Bearer {token}"}
    )
    assert response.status_code == 200
    assert response.json()["sub"] == "alice"
    assert response.json()["roles"] == ["user"]


def test_role_based_access_denies_regular_user(auth_client):
    token = issue_token(auth_client, "alice", ["user"])
    response = auth_client.get(
        "/api/v1/admin/diagnostics",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 403


def test_role_based_access_allows_admin(auth_client):
    token = issue_token(auth_client, "root", ["user", "admin"])
    response = auth_client.get(
        "/api/v1/admin/diagnostics",
        headers={"Authorization": f"Bearer {token}"},
    )
    assert response.status_code == 200
    assert response.json()["requested_by"] == "root"


def test_invalid_token_is_rejected(auth_client):
    response = auth_client.get(
        "/api/v1/auth/me", headers={"Authorization": "Bearer not-a-jwt"}
    )
    assert response.status_code == 401


def test_dev_token_endpoint_is_disabled_without_explicit_flag(auth_client, monkeypatch):
    monkeypatch.setenv("DEV_AUTH_ENABLED", "false")
    response = auth_client.post(
        "/api/v1/auth/dev-token", json={"username": "intruder"}
    )
    assert response.status_code == 404


def test_x_user_id_header_cannot_override_authenticated_identity(auth_client):
    token = issue_token(auth_client, "alice")
    response = auth_client.get(
        "/api/v1/auth/me",
        headers={"Authorization": f"Bearer {token}", "X-User-ID": "administrator"},
    )
    assert response.status_code == 200
    assert response.json()["sub"] == "alice"



def test_keycloak_rs256_token_validation(auth_client, monkeypatch):
    from datetime import datetime, timedelta, timezone
    from types import SimpleNamespace
    from cryptography.hazmat.primitives.asymmetric import rsa
    from app.neuro_fuzzy_service.api import auth as auth_module
    import jwt as pyjwt

    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    now = datetime.now(timezone.utc)
    claims = {
        "sub": "keycloak-user-123",
        "preferred_username": "keycloak-user",
        "iss": "https://id.example.test/realms/neuro-fuzzy",
        "aud": "neuro-fuzzy-api",
        "iat": now,
        "exp": now + timedelta(minutes=5),
        "realm_access": {"roles": ["user", "admin"]},
    }
    token = pyjwt.encode(claims, private_key, algorithm="RS256")
    monkeypatch.setenv("KEYCLOAK_ISSUER", claims["iss"])
    monkeypatch.setenv("KEYCLOAK_JWKS_URL", "https://id.example.test/realms/neuro-fuzzy/certs")
    monkeypatch.setenv("KEYCLOAK_AUDIENCE", "neuro-fuzzy-api")
    monkeypatch.setenv("AUTH_PROVIDER", "keycloak")

    class FakeJWKClient:
        def __init__(self, url, cache_keys=True):
            assert url == "https://id.example.test/realms/neuro-fuzzy/certs"

        def get_signing_key_from_jwt(self, token_value):
            return SimpleNamespace(key=private_key.public_key())

    monkeypatch.setattr(auth_module, "jwt", pyjwt)
    monkeypatch.setattr(pyjwt, "PyJWKClient", FakeJWKClient)
    verified = auth_module._verify_keycloak(token)
    assert verified["sub"] == "keycloak-user-123"
    assert "admin" in auth_module._keycloak_roles(verified)



def test_dataset_ownership_uses_verified_token_subject(auth_client):
    import io

    alice_token = issue_token(auth_client, "alice")
    upload = auth_client.post(
        "/api/v1/datasets/upload",
        headers={"Authorization": f"Bearer {alice_token}"},
        files={"file": ("sample.csv", io.BytesIO(b"x,y\n1,2\n2,3\n"), "text/csv")},
    )
    assert upload.status_code == 201
    dataset_id = upload.json()["dataset_id"]

    bob_token = issue_token(auth_client, "bob")
    response = auth_client.post(
        "/api/v1/networks/train",
        headers={"Authorization": f"Bearer {bob_token}"},
        json={
            "dataset_id": dataset_id,
            "feature_columns": ["x"],
            "target_columns": ["y"],
            "epochs": 10,
        },
    )
    assert response.status_code == 404
