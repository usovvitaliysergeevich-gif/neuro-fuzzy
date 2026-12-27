"""Tests for standalone ANFIS visualization script."""
from __future__ import annotations

from fastapi.testclient import TestClient

from app.neuro_fuzzy_service.main import app
from scripts.visualize_task import render_task_report


def test_visualize_task_renders_all_plots_and_tables_from_api_payloads(tmp_path):
    rows = ["x1,x2,y"]
    for i in range(1, 31):
        x1 = i * 0.5
        x2 = (i % 5) + 1
        y = 2.0 * x1 + 3.0 * x2
        rows.append(f"{x1},{x2},{y}")
    csv_bytes = ("\n".join(rows) + "\n").encode("utf-8")

    headers = {"X-User-ID": "vis-test-user"}
    with TestClient(app) as client:
        upload = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("vis_data.csv", csv_bytes, "text/csv")},
            headers=headers,
        )
        assert upload.status_code == 201
        dataset_id = upload.json()["dataset_id"]

        train = client.post(
            "/api/v1/networks/train",
            json={
                "dataset_id": dataset_id,
                "feature_columns": ["x1", "x2"],
                "target_columns": ["y"],
                "epochs": 30,
                "learning_rate": 0.03,
                "nodes_per_input": 2,
                "sugeno_order": 1,
                "random_state": 17,
            },
            headers=headers,
        )
        assert train.status_code == 202
        task_id = train.json()["task_id"]

        results = client.get(f"/api/v1/tasks/{task_id}/results", headers=headers).json()
        rules_payload = client.get(f"/api/v1/tasks/{task_id}/rules", headers=headers).json()

    generated = render_task_report(results, rules_payload, tmp_path / "plots")

    assert set(generated) == {
        "learning_curve",
        "actual_vs_predicted",
        "membership_functions",
        "metrics_csv",
        "summary_md",
    }
    for path in generated.values():
        assert path.is_file()
        assert path.stat().st_size > 0

    summary = generated["summary_md"].read_text(encoding="utf-8")
    assert "TS-1" in summary
    assert "R2" in summary
    assert "*x1" in summary
