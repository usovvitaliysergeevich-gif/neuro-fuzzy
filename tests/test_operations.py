from __future__ import annotations

from pathlib import Path

import yaml
from fastapi.testclient import TestClient

from app.neuro_fuzzy_service.api.app import app
from app.neuro_fuzzy_service.api.infrastructure import infra


def test_liveness_is_independent_of_infrastructure():
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_readiness_local_mode_reports_ready(monkeypatch):
    monkeypatch.setattr(infra, "enabled", False)
    with TestClient(app) as client:
        response = client.get("/health/ready")
    assert response.status_code == 200
    assert response.json()["dependencies"]["mode"] == "local"


def test_readiness_returns_503_when_infrastructure_dependency_is_missing(monkeypatch):
    async def no_connect():
        return None
    async def no_close():
        return None
    monkeypatch.setattr(infra, "connect", no_connect)
    monkeypatch.setattr(infra, "close", no_close)
    monkeypatch.setattr(infra, "enabled", True)
    monkeypatch.setattr(infra, "pool", None)
    monkeypatch.setattr(infra, "minio", None)
    monkeypatch.setattr(infra, "redis", None)
    monkeypatch.setattr(infra, "nats", None)
    monkeypatch.setattr(infra, "js", None)
    monkeypatch.setenv("KEYCLOAK_JWKS_URL", "http://127.0.0.1:1/invalid")
    with TestClient(app) as client:
        response = client.get("/health/ready")
    assert response.status_code == 503
    assert response.json()["status"] == "not_ready"


def test_request_id_is_returned_to_client():
    with TestClient(app) as client:
        response = client.get("/health", headers={"X-Request-ID": "test-request-123"})
    assert response.headers["X-Request-ID"] == "test-request-123"


def test_alembic_initial_migration_is_idempotent_and_preserves_existing_tables():
    migration = Path("migrations/versions/0001_initial_schema.py").read_text(encoding="utf-8")
    assert "CREATE TABLE IF NOT EXISTS nf_datasets" in migration
    assert "CREATE TABLE IF NOT EXISTS nf_tasks" in migration
    assert "DROP TABLE" not in migration


def test_compose_runs_migrations_before_api_and_worker():
    compose = yaml.safe_load(Path("docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]
    assert services["neuro-fuzzy-migrate"]["command"] == ["alembic", "upgrade", "head"]
    for service_name in ("neuro-fuzzy-api", "neuro-fuzzy-worker"):
        assert services[service_name]["depends_on"]["neuro-fuzzy-migrate"]["condition"] == "service_completed_successfully"
    assert "healthcheck" in services["neuro-fuzzy-api"]
