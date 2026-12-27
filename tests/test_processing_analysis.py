from __future__ import annotations

import io
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.neuro_fuzzy_service.api.app import app
from app.neuro_fuzzy_service.api.storage import store
from app.neuro_fuzzy_service.processing.analysis import MODEL_INDEX


@pytest.fixture()
def client(tmp_path, monkeypatch):
    store.root = tmp_path
    store.datasets_dir = tmp_path / "datasets"
    store.models_dir = tmp_path / "models"
    store.datasets_dir.mkdir(parents=True)
    store.models_dir.mkdir(parents=True)
    store.datasets.clear()
    store.tasks.clear()
    MODEL_INDEX.clear()
    with TestClient(app, headers={"X-User-ID": "alice"}) as c:
        yield c
    store.datasets.clear()
    store.tasks.clear()
    MODEL_INDEX.clear()


def upload(client, frame=None):
    if frame is None:
        frame = pd.DataFrame({
            "x": list(range(40)),
            "x2": [i * 2 + 1 for i in range(40)],
            "target": [3 * i + 2 for i in range(40)],
            "class": ["low" if i < 20 else "high" for i in range(40)],
            "category": ["A" if i % 2 == 0 else "B" for i in range(40)],
        })
    buf = io.BytesIO()
    frame.to_csv(buf, index=False)
    response = client.post("/api/v1/datasets/upload", files={"file": ("data.csv", buf.getvalue(), "text/csv")})
    assert response.status_code == 201, response.text
    return response.json()["dataset_id"]


def get_frame(client, dataset_id):
    response = client.get(f"/api/v1/datasets/{dataset_id}")
    assert response.status_code == 200
    return pd.DataFrame(response.json()["preview"])


def test_remove_columns_endpoint(client):
    dataset_id = upload(client)
    r = client.post(f"/api/v1/datasets/{dataset_id}/processing/remove-columns", json={"columns": ["x2"]})
    assert r.status_code == 200
    assert "x2" not in r.json()["columns"]
    assert "x2" not in get_frame(client, dataset_id).columns


def test_remove_rows_endpoint_and_bounds(client):
    dataset_id = upload(client)
    r = client.post(f"/api/v1/datasets/{dataset_id}/processing/remove-rows", json={"row_indices": [0, 1]})
    assert r.status_code == 200 and r.json()["rows"] == 38
    bad = client.post(f"/api/v1/datasets/{dataset_id}/processing/remove-rows", json={"row_indices": [999]})
    assert bad.status_code == 422


def test_edit_specific_cell_endpoint(client):
    dataset_id = upload(client)
    r = client.patch(f"/api/v1/datasets/{dataset_id}/processing/cell", json={"row_index": 0, "column": "x", "value": 123})
    assert r.status_code == 200
    assert get_frame(client, dataset_id).loc[0, "x"] == 123


def test_check_missing_values_endpoint(client):
    frame = pd.DataFrame({"a": [1, None, 3], "b": [None, "x", "y"]})
    dataset_id = upload(client, frame)
    r = client.get(f"/api/v1/datasets/{dataset_id}/processing/missing")
    assert r.status_code == 200
    assert r.json() == {"columns": {"a": 1, "b": 1}, "total_missing": 2, "rows_with_missing": 2}


def test_drop_rows_with_missing_values_endpoint(client):
    dataset_id = upload(client, pd.DataFrame({"a": [1, None, 3], "b": [4, 5, None]}))
    r = client.post(f"/api/v1/datasets/{dataset_id}/processing/drop-missing", json={})
    assert r.status_code == 200 and r.json()["rows"] == 1
    assert get_frame(client, dataset_id).isna().sum().sum() == 0


def test_fill_missing_with_numeric_mean_endpoint(client):
    dataset_id = upload(client, pd.DataFrame({"a": [2.0, None, 6.0], "b": [10, 20, 30]}))
    r = client.post(f"/api/v1/datasets/{dataset_id}/processing/fill-mean", json={})
    assert r.status_code == 200
    assert get_frame(client, dataset_id).loc[1, "a"] == pytest.approx(4.0)


def test_scaler_creates_new_columns_endpoint(client):
    dataset_id = upload(client)
    r = client.post(f"/api/v1/datasets/{dataset_id}/processing/scale", json={"columns": ["x"], "scaler": "minmax"})
    assert r.status_code == 200
    frame = get_frame(client, dataset_id)
    assert "x_scaled" in frame
    assert frame["x_scaled"].min() == pytest.approx(0)
    assert frame["x_scaled"].max() == pytest.approx(1)


def test_label_encoding_endpoint(client):
    dataset_id = upload(client)
    r = client.post(f"/api/v1/datasets/{dataset_id}/processing/encode", json={"columns": ["category"]})
    assert r.status_code == 200
    frame = get_frame(client, dataset_id)
    assert "category_encoded" in frame
    assert "category" not in frame
    assert set(frame["category_encoded"].unique()) == {0, 1}


def test_one_hot_encoding_endpoint(client):
    dataset_id = upload(client)
    r = client.post(f"/api/v1/datasets/{dataset_id}/processing/one-hot", json={"columns": ["category"]})
    assert r.status_code == 200
    frame = get_frame(client, dataset_id)
    assert "category_A" in frame and "category_B" in frame
    assert "category" not in frame


def test_processing_is_scoped_to_owner(client):
    dataset_id = upload(client)
    r = client.post(f"/api/v1/datasets/{dataset_id}/processing/remove-columns", headers={"X-User-ID": "bob"}, json={"columns": ["x"]})
    assert r.status_code == 404


def test_correlation_matrix_endpoint(client):
    dataset_id = upload(client)
    r = client.post("/api/v1/analysis/correlation", json={"dataset_id": dataset_id})
    assert r.status_code == 200
    assert r.json()["matrix"]["x"]["x2"] == pytest.approx(1.0)


@pytest.mark.parametrize("model_type", [
    "linear_regression", "ridge", "lasso", "svm", "svc", "knn", "knn_classifier",
    "decision_tree", "random_forest", "logistic_regression"
])
def test_all_seven_model_builders_available_through_api(client, model_type):
    dataset_id = upload(client)
    target = "class" if model_type in {"logistic_regression", "svc", "knn_classifier"} else "target"
    response = client.post("/api/v1/analysis/models", json={
        "dataset_id": dataset_id, "model_type": model_type,
        "feature_columns": ["x", "x2"], "target_column": target,
        "params": {"n_neighbors": 3, "n_estimators": 20},
    })
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["model_type"] == model_type
    assert body["metrics"]
    assert body["model_id"]
    prediction = client.post("/api/v1/analysis/predict", json={
        "model_id": body["model_id"], "features": {"x": 4, "x2": 9},
    })
    assert prediction.status_code == 200, prediction.text
    assert "prediction" in prediction.json()


def test_prediction_endpoint_and_model_ownership(client):
    dataset_id = upload(client)
    trained = client.post("/api/v1/analysis/models", json={
        "dataset_id": dataset_id, "model_type": "linear_regression",
        "feature_columns": ["x", "x2"], "target_column": "target",
    }).json()
    r = client.post("/api/v1/analysis/predict", json={
        "model_id": trained["model_id"], "features": {"x": 4, "x2": 9},
    })
    assert r.status_code == 200
    assert r.json()["prediction"] == pytest.approx(14.0, abs=1.0)
    denied = client.post("/api/v1/analysis/predict", headers={"X-User-ID": "bob"}, json={
        "model_id": trained["model_id"], "features": {"x": 4, "x2": 9},
    })
    assert denied.status_code == 404


def test_analysis_rejects_missing_or_invalid_columns(client):
    dataset_id = upload(client)
    r = client.post("/api/v1/analysis/models", json={
        "dataset_id": dataset_id, "model_type": "ridge",
        "feature_columns": ["does_not_exist"], "target_column": "target",
    })
    assert r.status_code == 422


def test_correlation_constant_column_returns_json_null(client):
    dataset_id = upload(client, pd.DataFrame({"a": [1, 1, 1, 1, 1], "b": [1, 2, 3, 4, 5]}))
    response = client.post("/api/v1/analysis/correlation", json={"dataset_id": dataset_id})
    assert response.status_code == 200
    assert response.json()["matrix"]["a"]["b"] is None


def test_model_prediction_metadata_can_be_reloaded_after_process_restart(client):
    dataset_id = upload(client)
    trained = client.post("/api/v1/analysis/models", json={
        "dataset_id": dataset_id, "model_type": "ridge",
        "feature_columns": ["x", "x2"], "target_column": "target",
    }).json()
    MODEL_INDEX.clear()
    response = client.post("/api/v1/analysis/predict", json={
        "model_id": trained["model_id"], "features": {"x": 4, "x2": 9},
    })
    assert response.status_code == 200, response.text


def test_invalid_scaler_and_missing_columns_are_rejected(client):
    dataset_id = upload(client)
    invalid_scaler = client.post(f"/api/v1/datasets/{dataset_id}/processing/scale", json={"columns": ["x"], "scaler": "unknown"})
    assert invalid_scaler.status_code == 422
    missing_column = client.post(f"/api/v1/datasets/{dataset_id}/processing/remove-columns", json={"columns": ["missing"]})
    assert missing_column.status_code == 422


def test_mean_imputation_rejects_non_numeric_column(client):
    dataset_id = upload(client, pd.DataFrame({"category": ["A", None, "B"], "value": [1, 2, 3]}))
    response = client.post(f"/api/v1/datasets/{dataset_id}/processing/fill-mean", json={"columns": ["category"]})
    assert response.status_code == 422


def test_one_hot_rejects_numeric_column(client):
    dataset_id = upload(client)
    response = client.post(f"/api/v1/datasets/{dataset_id}/processing/one-hot", json={"columns": ["x"]})
    assert response.status_code == 422


def test_logistic_regression_supports_l1_penalty(client):
    dataset_id = upload(client)
    response = client.post("/api/v1/analysis/models", json={
        "dataset_id": dataset_id, "model_type": "logistic_regression",
        "feature_columns": ["x", "x2"], "target_column": "class",
        "params": {"penalty": "l1"},
    })
    assert response.status_code == 200, response.text


def test_analysis_rejects_unknown_model_type(client):
    dataset_id = upload(client)
    response = client.post("/api/v1/analysis/models", json={
        "dataset_id": dataset_id, "model_type": "unknown",
        "feature_columns": ["x"], "target_column": "target",
    })
    assert response.status_code == 422


@pytest.mark.parametrize("scaler", ["standard", "minmax", "robust", "maxabs"])
def test_each_supported_scaler_creates_a_column(client, scaler):
    dataset_id = upload(client)
    response = client.post(f"/api/v1/datasets/{dataset_id}/processing/scale", json={
        "columns": ["x"], "scaler": scaler,
    })
    assert response.status_code == 200, response.text
    assert "x_scaled" in response.json()["columns"]
