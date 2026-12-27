"""Static regression checks for the Docker Compose and Keycloak configuration."""
from __future__ import annotations

import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_worker_disables_inherited_http_healthcheck():
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    worker = compose["services"]["neuro-fuzzy-worker"]
    assert worker["healthcheck"] == {"disable": True}


def test_minio_uses_accessible_bitnami_image():
    compose = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    minio = compose["services"]["minio"]
    assert minio["image"] == "bitnamilegacy/minio:latest"
    assert "command" not in minio


def test_keycloak_realm_has_one_hour_access_tokens_and_user_emails():
    realm = json.loads((ROOT / "keycloak" / "realm-neuro-fuzzy.json").read_text(encoding="utf-8"))
    assert realm["accessTokenLifespan"] == 3600
    users = {user["username"]: user for user in realm["users"]}
    assert users["demo"]["email"]
    assert users["admin"]["email"]


def test_cli_client_explicitly_maps_sub_username_email_and_realm_roles():
    realm = json.loads((ROOT / "keycloak" / "realm-neuro-fuzzy.json").read_text(encoding="utf-8"))
    cli = next(client for client in realm["clients"] if client["clientId"] == "neuro-fuzzy-cli")
    assert cli["directAccessGrantsEnabled"] is True
    mappers = {mapper["name"]: mapper for mapper in cli["protocolMappers"]}
    # In Keycloak 26 custom realm imports with custom clientScopes,
    # an explicit oidc-sub-mapper guarantees the `sub` claim is present.
    assert mappers["sub"]["protocolMapper"] == "oidc-sub-mapper"
    assert mappers["sub"]["config"]["access.token.claim"] == "true"
    assert mappers["preferred-username"]["config"]["claim.name"] == "preferred_username"
    assert mappers["email"]["config"]["claim.name"] == "email"
    assert mappers["realm-roles"]["config"]["claim.name"] == "realm_access.roles"
    assert "nf-api-audience" in cli["defaultClientScopes"]
