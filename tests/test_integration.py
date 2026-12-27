from __future__ import annotations
from pathlib import Path

import asyncio
import io
import json
from uuid import UUID

import yaml
from fastapi.testclient import TestClient

from app.neuro_fuzzy_service.api.app import app
from app.neuro_fuzzy_service.api.infrastructure import infra
from app.neuro_fuzzy_service.api.storage import store
from app.neuro_fuzzy_service import worker


class FakeJetStreamMessage:
    def __init__(self, payload):
        self.data = json.dumps(payload, default=str).encode("utf-8")
        self.acked = False
        self.naked = False

    async def ack(self):
        self.acked = True

    async def nak(self, delay=None):
        self.naked = True

    async def in_progress(self):
        return None


def _csv_bytes(rows=60):
    lines = ["depth,gradient,anomaly"]
    for i in range(rows):
        x = -1.0 + 2.0 * i / (rows - 1)
        g = ((i * 13) % 29) / 14.0 - 1.0
        y = 0.7 * x * x + 0.25 * g
        lines.append(f"{x},{g},{y}")
    return ("\n".join(lines)).encode()


def test_api_to_worker_to_anfis_end_to_end_with_infrastructure_fakes(
    tmp_path, monkeypatch
):
    """Exercise upload -> durable-queue contract -> Worker -> ANFIS -> result API."""
    store.root = tmp_path
    store.datasets_dir = tmp_path / "datasets"
    store.models_dir = tmp_path / "models"
    store.datasets_dir.mkdir(parents=True)
    store.models_dir.mkdir(parents=True)
    store.datasets.clear()
    store.tasks.clear()
    monkeypatch.setenv("AUTH_ENABLED", "false")
    monkeypatch.setattr(infra, "enabled", False)

    with TestClient(app) as client:
        uploaded = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("field.csv", io.BytesIO(_csv_bytes()), "text/csv")},
        )
        assert uploaded.status_code == 201
        dataset_id = UUID(uploaded.json()["dataset_id"])
        dataset = store.get_dataset(dataset_id, "local-user")
        assert dataset is not None

        queue = []
        durable = {}

        async def get_dataset(dataset_id_arg, owner_id, local_store):
            assert dataset_id_arg == dataset_id
            assert owner_id == "local-user"
            return dataset

        async def register_task(record):
            durable[record["task_id"]] = dict(record)

        async def enqueue(payload):
            queue.append(payload)

        async def get_task(task_id, owner_id):
            item = store.get_task(task_id, owner_id)
            if item is not None:
                return item
            return durable.get(task_id)

        async def claim_task(task_id, owner_id):
            current = await get_task(task_id, owner_id)
            if not current or current.get("status") != "pending":
                return False
            durable[task_id] = {**current, "status": "training"}
            return True

        async def update_task(task_id, patch):
            current = store.get_task(task_id, "local-user") or durable.get(task_id, {})
            updated = {**current, **patch}
            durable[task_id] = updated
            store.put_task(task_id, patch)

        async def publish(subject, payload):
            return None

        async def save_artifacts(task_id, result):
            return None

        async def is_cancel_requested(task_id):
            return False

        monkeypatch.setattr(infra, "enabled", True)
        monkeypatch.setattr(infra, "get_dataset", get_dataset)
        monkeypatch.setattr(infra, "register_task", register_task)
        monkeypatch.setattr(infra, "enqueue_training", enqueue)
        monkeypatch.setattr(infra, "get_task", get_task)
        monkeypatch.setattr(infra, "claim_task", claim_task)
        monkeypatch.setattr(infra, "update_task", update_task)
        monkeypatch.setattr(infra, "publish", publish)
        monkeypatch.setattr(infra, "save_model_artifacts", save_artifacts)
        monkeypatch.setattr(infra, "is_cancel_requested", is_cancel_requested)

        response = client.post(
            "/api/v1/networks/train",
            json={
                "dataset_id": str(dataset_id),
                "feature_columns": ["depth", "gradient"],
                "target_columns": ["anomaly"],
                "epochs": 12,
                "learning_rate": 0.02,
                "nodes_per_input": 2,
            },
        )
        assert response.status_code == 202
        assert len(queue) == 1
        job = queue.pop(0)
        task_id = UUID(job["task_id"])
        assert job["dataset_id"] == str(dataset_id)

        message = FakeJetStreamMessage(job)
        asyncio.run(worker.process_message(message))
        assert message.acked and not message.naked

        final = asyncio.run(get_task(task_id, "local-user"))
        assert final["status"] == "completed"
        assert final["result"]["rules_count"] == 4
        assert set(final["result"]["metrics"]) == {"mse", "rmse", "mae", "r2"}
        assert (store.models_dir / f"{task_id}.npz").is_file()

        # The API's read path must expose the result produced by the Worker.
        status = client.get(f"/api/v1/tasks/{task_id}")
        assert status.status_code == 200
        assert status.json()["status"] == "completed"
        results = client.get(f"/api/v1/tasks/{task_id}/results")
        assert results.status_code == 200
        assert results.json()["rules_count"] == 4
        model = client.get(f"/api/v1/tasks/{task_id}/model")
        assert model.status_code == 200
        assert model.content[:2] == b"PK"

    store.datasets.clear()
    store.tasks.clear()
    monkeypatch.setattr(infra, "enabled", False)


def test_compose_contains_expected_services_and_health_gates():
    compose = yaml.safe_load(Path("docker-compose.yml").read_text(encoding="utf-8"))
    services = compose["services"]
    expected = {
        "neuro-fuzzy-api", "neuro-fuzzy-worker", "neuro-fuzzy-migrate",
        "postgres", "minio", "redis", "nats", "keycloak",
    }
    assert expected.issubset(services)
    assert services["neuro-fuzzy-api"]["depends_on"]["neuro-fuzzy-migrate"]["condition"] == "service_completed_successfully"
    assert services["neuro-fuzzy-worker"]["depends_on"]["neuro-fuzzy-migrate"]["condition"] == "service_completed_successfully"
    assert "healthcheck" in services["postgres"]
    assert "healthcheck" in services["redis"]
    assert "healthcheck" in services["nats"]


def test_compose_database_urls_are_compatible():
    compose = yaml.safe_load(Path("docker-compose.yml").read_text(encoding="utf-8"))
    api_env = compose["services"]["neuro-fuzzy-api"]["environment"]
    worker_env = compose["services"]["neuro-fuzzy-worker"]["environment"]
    migration_env = compose["services"]["neuro-fuzzy-migrate"]["environment"]
    assert api_env["DB_URL"].startswith("postgresql://")
    assert worker_env["DB_URL"] == api_env["DB_URL"]
    assert migration_env["DB_URL"].startswith("postgresql+asyncpg://")


def test_readme_documents_docker_and_local_test_modes():
    readme = Path("README.md").read_text(encoding="utf-8")
    assert "docker compose" in readme.lower()
    assert "INFRA_ENABLED=false" in readme


def test_requirements_file_has_one_dependency_per_line():
    from pathlib import Path
    lines = Path("requirements-api.txt").read_text(encoding="utf-8").splitlines()
    assert lines
    assert all(line.strip() and not line.startswith("#") for line in lines)
    assert all(r"\n" not in line for line in lines)
    assert "SQLAlchemy==2.0.44" in lines
    assert "alembic==1.17.1" in lines


def test_compose_uses_environment_overrides_for_development_secrets():
    compose = yaml.safe_load(Path("docker-compose.yml").read_text(encoding="utf-8"))
    api_env = compose["services"]["neuro-fuzzy-api"]["environment"]
    postgres_env = compose["services"]["postgres"]["environment"]
    minio_env = compose["services"]["minio"]["environment"]
    assert "${POSTGRES_PASSWORD" in api_env["DB_URL"]
    assert "${POSTGRES_PASSWORD" in postgres_env["POSTGRES_PASSWORD"]
    assert "${MINIO_ROOT_PASSWORD" in minio_env["MINIO_ROOT_PASSWORD"]
