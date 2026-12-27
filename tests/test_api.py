from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.neuro_fuzzy_service.api.app import app
from app.neuro_fuzzy_service.api.storage import store


@pytest.fixture()
def client(tmp_path, monkeypatch):
    store.root = tmp_path
    store.datasets_dir = tmp_path / "datasets"
    store.models_dir = tmp_path / "models"
    store.datasets_dir.mkdir(parents=True)
    store.models_dir.mkdir(parents=True)
    store.datasets.clear()
    store.tasks.clear()
    with TestClient(app) as test_client:
        yield test_client
    store.datasets.clear()
    store.tasks.clear()


def make_csv(path: Path, rows: int = 60) -> None:
    rng = np.random.default_rng(42)
    x1 = rng.uniform(-1, 1, rows)
    x2 = rng.uniform(-1, 1, rows)
    y = np.sin(1.7 * x1) + 0.3 * x2**2
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["depth", "gradient", "anomaly"])
        writer.writerows(zip(x1, x2, y))


def upload_demo(client):
    # In-memory multipart upload; no test fixture files are required.
    import io
    rows = ["depth,gradient,anomaly"]
    for i in range(60):
        x1 = -1.0 + 2.0 * i / 59
        x2 = ((i * 17) % 31) / 15.0 - 1.0
        y = float(np.sin(1.7 * x1) + 0.3 * x2**2)
        rows.append(f"{x1},{x2},{y}")
    response = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("field.csv", io.BytesIO("\n".join(rows).encode()), "text/csv")},
    )
    return response


def test_health_endpoint(client):
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_upload_csv_returns_metadata(client):
    response = upload_demo(client)
    assert response.status_code == 201
    body = response.json()
    assert body["rows"] == 60
    assert body["columns"] == ["depth", "gradient", "anomaly"]
    assert store.get_dataset(__import__("uuid").UUID(body["dataset_id"]), "local-user") is not None


def test_upload_rejects_non_csv(client):
    response = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("field.txt", b"not csv", "text/plain")},
    )
    assert response.status_code == 400


def test_training_workflow_completes_and_returns_metrics(client):
    uploaded = upload_demo(client)
    dataset_id = uploaded.json()["dataset_id"]
    response = client.post(
        "/api/v1/networks/train",
        json={
            "dataset_id": dataset_id,
            "feature_columns": ["depth", "gradient"],
            "target_columns": ["anomaly"],
            "epochs": 20,
            "learning_rate": 0.03,
            "nodes_per_input": 2,
        },
    )
    assert response.status_code == 202
    task_id = response.json()["task_id"]

    status = client.get(f"/api/v1/tasks/{task_id}")
    assert status.status_code == 200
    assert status.json()["status"] == "completed"
    assert status.json()["current_epoch"] == 20

    results = client.get(f"/api/v1/tasks/{task_id}/results")
    assert results.status_code == 200
    payload = results.json()
    assert payload["split"] == {"train": 42, "validation": 9, "test": 9}
    assert set(payload["metrics"]) == {"mse", "rmse", "mae", "r2"}
    assert payload["rules_count"] == 4

    model = client.get(f"/api/v1/tasks/{task_id}/model")
    assert model.status_code == 200
    assert model.content[:2] == b"PK"

    rules = client.get(f"/api/v1/tasks/{task_id}/rules")
    assert rules.status_code == 200
    assert len(rules.json()["rules"]) == 4


def test_dataset_is_not_visible_to_another_owner(client):
    uploaded = upload_demo(client)
    dataset_id = uploaded.json()["dataset_id"]
    response = client.post(
        "/api/v1/networks/train",
        headers={"X-User-ID": "different-user"},
        json={
            "dataset_id": dataset_id,
            "feature_columns": ["depth", "gradient"],
            "target_columns": ["anomaly"],
            "epochs": 10,
        },
    )
    assert response.status_code == 404


def test_training_rejects_overlapping_columns(client):
    uploaded = upload_demo(client)
    response = client.post(
        "/api/v1/networks/train",
        json={
            "dataset_id": uploaded.json()["dataset_id"],
            "feature_columns": ["depth", "anomaly"],
            "target_columns": ["anomaly"],
            "epochs": 10,
        },
    )
    assert response.status_code == 422
