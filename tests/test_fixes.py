"""Regression tests: JSONB parsing, rule-count cap and ANFIS predict."""
from __future__ import annotations

import io
import uuid

import numpy as np
import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from app.neuro_fuzzy_service.api.app import app
from app.neuro_fuzzy_service.api.infrastructure import _parse_feature_list
from app.neuro_fuzzy_service.api.schemas import MAX_RULES, AnfisPredictRequest, TrainingRequest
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


def upload_demo(client):
    rows = ["depth,gradient,anomaly"]
    for i in range(60):
        x1 = -1.0 + 2.0 * i / 59
        x2 = ((i * 17) % 31) / 15.0 - 1.0
        y = float(np.sin(1.7 * x1) + 0.3 * x2**2)
        rows.append(f"{x1},{x2},{y}")
    return client.post(
        "/api/v1/datasets/upload",
        files={"file": ("field.csv", io.BytesIO("\n".join(rows).encode()), "text/csv")},
    )


def train_demo(client, dataset_id):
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
    return response.json()["task_id"]


# --- JSONB string parsing in restore_analysis_model -------------------

def test_parse_feature_list_accepts_json_string():
    # asyncpg without a JSON codec returns JSONB as str; list(str) would
    # split the text into characters, so json.loads must be applied.
    assert _parse_feature_list('["depth", "gradient"]') == ["depth", "gradient"]


def test_parse_feature_list_accepts_parsed_sequence():
    assert _parse_feature_list(["a", "b"]) == ["a", "b"]
    assert _parse_feature_list(("x",)) == ["x"]


# --- rule base size cap in TrainingRequest ----------------------------

def test_training_request_rejects_oversized_rule_base():
    features = [f"f{i}" for i in range(12)]  # 3 ** 12 = 531441 rules
    with pytest.raises(ValidationError) as exc_info:
        TrainingRequest(
            dataset_id=uuid.uuid4(),
            feature_columns=features,
            target_columns=["y"],
            nodes_per_input=3,
        )
    assert "exceeds the limit" in str(exc_info.value)


def test_training_request_allows_rule_base_at_limit():
    features = [f"f{i}" for i in range(10)]  # 2 ** 10 = 1024 == MAX_RULES
    request = TrainingRequest(
        dataset_id=uuid.uuid4(),
        feature_columns=features,
        target_columns=["y"],
        nodes_per_input=2,
    )
    assert request.nodes_per_input ** len(request.feature_columns) == MAX_RULES


def test_training_endpoint_rejects_oversized_rule_base(client):
    uploaded = upload_demo(client)
    features = [f"col{i}" for i in range(12)] + ["depth", "gradient"]
    response = client.post(
        "/api/v1/networks/train",
        json={
            "dataset_id": uploaded.json()["dataset_id"],
            # Columns that do not exist would fail later; the rule cap must
            # fire first, so expect 422 with a rule-size message.
            "feature_columns": features[:10] + ["depth", "gradient"],
            "target_columns": ["anomaly"],
            "nodes_per_input": 3,  # 3 ** 12 = 531441 > MAX_RULES
        },
    )
    assert response.status_code == 422


# --- ANFIS inference endpoint -----------------------------------------

def test_anfis_predict_returns_values_for_valid_rows(client):
    uploaded = upload_demo(client)
    task_id = train_demo(client, uploaded.json()["dataset_id"])

    response = client.post(
        f"/api/v1/tasks/{task_id}/predict",
        json={"rows": [[0.5, -0.2], [-1.0, 0.9]]},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["feature_columns"] == ["depth", "gradient"]
    assert len(body["predictions"]) == 2
    assert all(isinstance(value, float) for value in body["predictions"])


def test_anfis_predict_rejects_wrong_row_length(client):
    uploaded = upload_demo(client)
    task_id = train_demo(client, uploaded.json()["dataset_id"])

    response = client.post(
        f"/api/v1/tasks/{task_id}/predict",
        json={"rows": [[0.5]]},  # needs exactly 2 features
    )
    assert response.status_code == 422


def test_anfis_predict_requires_completed_task(client):
    uploaded = upload_demo(client)
    missing = uuid.uuid4()
    response = client.post(
        f"/api/v1/tasks/{missing}/predict",
        json={"rows": [[0.5, -0.2]]},
    )
    assert response.status_code == 404


def test_anfis_predict_request_schema_bounds():
    with pytest.raises(ValidationError):
        AnfisPredictRequest(rows=[])
    request = AnfisPredictRequest(rows=[[1.0, 2.0]])
    assert request.rows == [[1.0, 2.0]]