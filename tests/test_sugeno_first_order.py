"""Tests for 1st-order Takagi-Sugeno inference and hybrid least-squares training."""
from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from app.neuro_fuzzy_service.core.metrics import r2_score
from app.neuro_fuzzy_service.core.network import FuzzyNeuralNetwork
from app.neuro_fuzzy_service.main import app


def test_ts1_output_layer_gradients_match_finite_differences():
    np.random.seed(42)
    net = FuzzyNeuralNetwork(input_dim=3, nodes_per_input=2, output_dim=2, sugeno_order=1)
    x = np.random.randn(6, 3)
    y = np.random.randn(6, 2)
    eps = 1e-6

    mu = net.fuzz.forward(x)
    w = net.rule.forward(mu)
    w_bar = net.norm.forward(w)
    pred = net.output.forward(w_bar, x)
    grad_y = (pred - y) / len(x)

    analytic_gp = net.output.backward(w_bar, grad_y, x)
    numeric_gp = np.zeros_like(net.output.p)
    for idx in np.ndindex(net.output.p.shape):
        orig = net.output.p[idx]
        net.output.p[idx] = orig + eps
        loss_p = 0.5 * np.sum((net.forward(x) - y) ** 2) / len(x)
        net.output.p[idx] = orig - eps
        loss_m = 0.5 * np.sum((net.forward(x) - y) ** 2) / len(x)
        net.output.p[idx] = orig
        numeric_gp[idx] = (loss_p - loss_m) / (2 * eps)

    np.testing.assert_allclose(analytic_gp, numeric_gp, atol=1e-6, rtol=1e-5)

    analytic_gwb = net.output.grad_w_bar(grad_y, x)
    numeric_gwb = np.zeros_like(w_bar)
    for idx in np.ndindex(w_bar.shape):
        wb_p = w_bar.copy()
        wb_m = w_bar.copy()
        wb_p[idx] += eps
        wb_m[idx] -= eps
        loss_p = 0.5 * np.sum((net.output.forward(wb_p, x) - y) ** 2) / len(x)
        loss_m = 0.5 * np.sum((net.output.forward(wb_m, x) - y) ** 2) / len(x)
        numeric_gwb[idx] = (loss_p - loss_m) / (2 * eps)

    np.testing.assert_allclose(analytic_gwb, numeric_gwb, atol=1e-6, rtol=1e-5)


def test_ts1_hybrid_training_achieves_high_accuracy_on_nonlinear_function():
    rng = np.random.default_rng(2026)
    x = rng.uniform(-1.0, 1.0, (260, 4))
    y = (np.sin(2.0 * x[:, 0]) + 0.5 * x[:, 1] ** 2 + 0.3 * x[:, 2] * x[:, 3]).reshape(-1, 1)
    x_train, y_train = x[:200], y[:200]
    x_test, y_test = x[200:], y[200:]

    np.random.seed(17)
    net = FuzzyNeuralNetwork(input_dim=4, nodes_per_input=2, output_dim=1, sugeno_order=1)
    for _ in range(60):
        used_lse = net.fit_consequents(x_train, y_train, l2_reg=1e-2)
        pred = net.forward(x_train)
        net.backward(x_train, pred - y_train, lr=0.03, update_consequents=not used_lse)
        if used_lse:
            net.fit_consequents(x_train, y_train, l2_reg=1e-2)

    test_pred = net.forward(x_test)
    assert r2_score(y_test, test_pred) > 0.95


def test_ts1_save_load_and_rule_extraction(tmp_path):
    np.random.seed(7)
    net = FuzzyNeuralNetwork(input_dim=2, nodes_per_input=2, output_dim=1, sugeno_order=1)
    x = np.array([[0.2, -0.5], [1.1, 0.4], [-0.8, 0.9]])
    expected = net.forward(x)

    path = tmp_path / "ts1_model.npz"
    net.save(str(path))
    loaded = FuzzyNeuralNetwork.load(str(path))

    assert loaded.sugeno_order == 1
    np.testing.assert_allclose(loaded.forward(x), expected, atol=1e-12)

    rules = loaded.extract_rules()
    assert len(rules) == 4
    first = rules[0]
    assert isinstance(first["consequent"], dict)
    assert len(first["consequent"]["coefficients"]) == 2
    assert isinstance(first["consequent"]["bias"], float)
    assert "*x1" in first["rule_text"] and "*x2" in first["rule_text"]


def test_api_ts1_training_returns_plot_data_rules_and_accurate_predictions():
    rows = ["x1,x2,y"]
    for i in range(1, 31):
        x1 = i * 0.5
        x2 = (i % 5) + 1
        y = 2.0 * x1 + 3.0 * x2
        rows.append(f"{x1},{x2},{y}")
    csv_bytes = ("\n".join(rows) + "\n").encode("utf-8")

    headers = {"X-User-ID": "ts1-api-test-user"}
    with TestClient(app) as client:
        upload = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("linear_ts1.csv", csv_bytes, "text/csv")},
            headers=headers,
        )
        assert upload.status_code == 201
        dataset_id = upload.json()["dataset_id"]

        bad = client.post(
            "/api/v1/networks/train",
            json={
                "dataset_id": dataset_id,
                "feature_columns": ["x1", "x2"],
                "target_columns": ["y"],
                "sugeno_order": 2,
            },
            headers=headers,
        )
        assert bad.status_code == 422

        train = client.post(
            "/api/v1/networks/train",
            json={
                "dataset_id": dataset_id,
                "feature_columns": ["x1", "x2"],
                "target_columns": ["y"],
                "epochs": 40,
                "learning_rate": 0.03,
                "nodes_per_input": 2,
                "sugeno_order": 1,
                "random_state": 17,
            },
            headers=headers,
        )
        assert train.status_code == 202
        task_id = train.json()["task_id"]

        results_resp = client.get(f"/api/v1/tasks/{task_id}/results", headers=headers)
        assert results_resp.status_code == 200
        results = results_resp.json()
        assert results["sugeno_order"] == 1
        assert results["metrics"]["r2"] > 0.95
        assert len(results["history"]["epochs"]) == 40
        assert len(results["history"]["train_loss"]) == 40
        assert len(results["history"]["val_loss"]) == 40
        assert len(results["test_predictions"]["y_true"]) == results["split"]["test"]
        assert len(results["test_predictions"]["y_pred"]) == results["split"]["test"]

        rules_resp = client.get(f"/api/v1/tasks/{task_id}/rules", headers=headers)
        assert rules_resp.status_code == 200
        rules_payload = rules_resp.json()
        assert rules_payload["sugeno_order"] == 1
        assert len(rules_payload["scaler"]["mean"]) == 2
        assert isinstance(rules_payload["rules"][0]["consequent"], dict)

        predict_resp = client.post(
            f"/api/v1/tasks/{task_id}/predict",
            json={"rows": [[5.0, 2.0], [10.0, 3.0]]},
            headers=headers,
        )
        assert predict_resp.status_code == 200
        preds = predict_resp.json()["predictions"]
        assert abs(preds[0] - 16.0) < 1.5
        assert abs(preds[1] - 29.0) < 1.5
