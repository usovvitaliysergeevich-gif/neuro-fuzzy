"""End-to-end smoke test against a running Docker Compose stack.

Checks health/readiness, Keycloak authentication, RBAC, per-user dataset isolation,
rule-base size limits, async ANFIS TS-1 training via NATS/Worker, predictions,
and optionally renders plots via scripts/visualize_task.py.

Usage:
    python scripts/smoke_test_docker.py --visualize
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
import uuid
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen


def _request(
    method: str,
    url: str,
    *,
    headers: dict[str, str] | None = None,
    json_body: dict[str, Any] | None = None,
    form_body: dict[str, str] | None = None,
    raw_body: bytes | None = None,
    timeout: int = 20,
) -> tuple[int, Any]:
    req_headers = dict(headers or {})
    data = raw_body
    if json_body is not None:
        data = json.dumps(json_body).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/json")
    elif form_body is not None:
        data = urlencode(form_body).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/x-www-form-urlencoded")

    req = Request(url, data=data, headers=req_headers, method=method)
    try:
        with urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, (json.loads(raw) if raw else None)
    except HTTPError as err:
        raw = err.read().decode("utf-8", errors="replace")
        try:
            body = json.loads(raw) if raw else None
        except json.JSONDecodeError:
            body = raw
        return err.code, body


def _upload_csv(api_url: str, token: str, filename: str, csv_text: str) -> tuple[int, Any]:
    boundary = f"----nfsmoke{uuid.uuid4().hex}"
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
        f"Content-Type: text/csv\r\n\r\n"
        f"{csv_text}\r\n"
        f"--{boundary}--\r\n"
    ).encode("utf-8")
    return _request(
        "POST",
        f"{api_url.rstrip('/')}/api/v1/datasets/upload",
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        },
        raw_body=body,
    )


def wait_for_ready(api_url: str, timeout_s: int = 90) -> None:
    deadline = time.time() + timeout_s
    last_err = None
    while time.time() < deadline:
        try:
            status, payload = _request("GET", f"{api_url.rstrip('/')}/health/ready", timeout=5)
            if status == 200 and isinstance(payload, dict) and payload.get("status") == "ready":
                return
            last_err = f"HTTP {status}: {payload}"
        except (URLError, OSError) as exc:
            last_err = str(exc)
        time.sleep(2)
    raise RuntimeError(f"API did not become ready within {timeout_s}s (last error: {last_err})")


def get_token(keycloak_url: str, realm: str, client_id: str, username: str, password: str) -> str:
    url = f"{keycloak_url.rstrip('/')}/realms/{realm}/protocol/openid-connect/token"
    status, payload = _request(
        "POST",
        url,
        form_body={
            "grant_type": "password",
            "client_id": client_id,
            "username": username,
            "password": password,
        },
    )
    if status != 200 or not isinstance(payload, dict) or "access_token" not in payload:
        raise RuntimeError(f"Keycloak login failed for {username}: HTTP {status} {payload}")
    return str(payload["access_token"])


def build_synthetic_csv() -> str:
    lines = ["x1,x2,y"]
    for i in range(12):
        for j in range(10):
            x1 = round(i * 0.5, 3)
            x2 = round(1.0 + j * 0.4, 3)
            y = round(2.0 * x1 + 3.0 * x2 + 0.5 * math.sin(x1) + 0.2 * (x2 ** 2), 6)
            lines.append(f"{x1},{x2},{y}")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Docker stack integration smoke test.")
    parser.add_argument("--api-url", default="http://localhost:8000")
    parser.add_argument("--keycloak-url", default="http://localhost:8081")
    parser.add_argument("--realm", default="neuro-fuzzy")
    parser.add_argument("--client-id", default="neuro-fuzzy-cli")
    parser.add_argument("--visualize", action="store_true", help="Render PNG plots and summary tables for the trained task")
    args = parser.parse_args()

    api = args.api_url.rstrip("/")

    print("1. Waiting for /health/ready ...")
    wait_for_ready(api)
    status, health = _request("GET", f"{api}/health")
    assert status == 200 and health["status"] == "ok", f"/health failed: {status} {health}"
    print("   OK: API and all dependencies are ready")

    print("2. Checking Keycloak tokens and RBAC ...")
    demo_token = get_token(args.keycloak_url, args.realm, args.client_id, "demo", "demo-change-me")
    admin_token = get_token(args.keycloak_url, args.realm, args.client_id, "admin", "admin-change-me")

    demo_headers = {"Authorization": f"Bearer {demo_token}"}
    admin_headers = {"Authorization": f"Bearer {admin_token}"}

    st, me_demo = _request("GET", f"{api}/api/v1/auth/me", headers=demo_headers)
    assert st == 200 and me_demo["username"] == "demo" and "user" in me_demo["roles"], me_demo

    st, me_admin = _request("GET", f"{api}/api/v1/auth/me", headers=admin_headers)
    assert st == 200 and me_admin["username"] == "admin" and "admin" in me_admin["roles"], me_admin

    st_demo_diag, _ = _request("GET", f"{api}/api/v1/admin/diagnostics", headers=demo_headers)
    assert st_demo_diag == 403, f"Expected 403 for demo on /admin/diagnostics, got {st_demo_diag}"

    st_admin_diag, diag = _request("GET", f"{api}/api/v1/admin/diagnostics", headers=admin_headers)
    assert st_admin_diag == 200 and diag["infrastructure"]["jetstream"] is True, diag
    print("   OK: demo -> 403, admin -> 200 (all infra flags True)")

    print("3. Uploading dataset and checking cross-user isolation ...")
    st, uploaded = _upload_csv(api, demo_token, "smoke_ts1.csv", build_synthetic_csv())
    assert st == 201, f"Upload failed: {st} {uploaded}"
    dataset_id = uploaded["dataset_id"]

    st_iso, _ = _request("GET", f"{api}/api/v1/datasets/{dataset_id}", headers=admin_headers)
    assert st_iso == 404, f"Expected 404 for another user's dataset, got {st_iso}"
    print(f"   OK: dataset_id={dataset_id} (hidden from other users: HTTP 404)")

    print("4. Checking MAX_RULES=1024 protection ...")
    st_cap, cap_body = _request(
        "POST",
        f"{api}/api/v1/networks/train",
        headers=demo_headers,
        json_body={
            "dataset_id": dataset_id,
            "feature_columns": ["f1", "f2", "f3", "f4", "f5"],
            "target_columns": ["y"],
            "nodes_per_input": 5,
            "epochs": 10,
        },
    )
    assert st_cap == 422, f"Expected 422 for oversized rule base, got {st_cap}: {cap_body}"
    print("   OK: 5^5 = 3125 rules rejected with HTTP 422")

    print("5. Running async ANFIS TS-1 training via NATS + Worker ...")
    st_train, train_resp = _request(
        "POST",
        f"{api}/api/v1/networks/train",
        headers=demo_headers,
        json_body={
            "dataset_id": dataset_id,
            "feature_columns": ["x1", "x2"],
            "target_columns": ["y"],
            "epochs": 60,
            "learning_rate": 0.03,
            "nodes_per_input": 2,
            "sugeno_order": 1,
            "random_state": 17,
        },
    )
    assert st_train == 202, f"Train enqueue failed: {st_train} {train_resp}"
    task_id = train_resp["task_id"]

    deadline = time.time() + 60
    task_status = "pending"
    while time.time() < deadline:
        st_s, s_body = _request("GET", f"{api}/api/v1/tasks/{task_id}", headers=demo_headers)
        assert st_s == 200, f"Status check failed: {st_s} {s_body}"
        task_status = s_body["status"]
        if task_status in {"completed", "failed", "cancelled"}:
            break
        time.sleep(1)
    assert task_status == "completed", f"Task did not complete: {task_status}"

    st_res, results = _request("GET", f"{api}/api/v1/tasks/{task_id}/results", headers=demo_headers)
    assert st_res == 200, f"Results failed: {st_res} {results}"
    assert results["sugeno_order"] == 1
    assert results["metrics"]["r2"] > 0.95, f"Low R2: {results['metrics']}"
    assert len(results["history"]["epochs"]) == 60
    assert len(results["test_predictions"]["y_true"]) == results["split"]["test"]

    st_rules, rules_payload = _request("GET", f"{api}/api/v1/tasks/{task_id}/rules", headers=demo_headers)
    assert st_rules == 200 and len(rules_payload["rules"]) == 4
    assert isinstance(rules_payload["rules"][0]["consequent"], dict)
    for rule in rules_payload["rules"]:
        for ant in rule["antecedents"]:
            assert ant["sigma"] >= 0.2, f"Sigma collapsed: {ant}"

    probe_rows = [[2.5, 3.0], [4.0, 2.2]]
    expected = [
        2.0 * r[0] + 3.0 * r[1] + 0.5 * math.sin(r[0]) + 0.2 * (r[1] ** 2)
        for r in probe_rows
    ]
    st_pred, pred_body = _request(
        "POST",
        f"{api}/api/v1/tasks/{task_id}/predict",
        headers=demo_headers,
        json_body={"rows": probe_rows},
    )
    assert st_pred == 200, f"Predict failed: {st_pred} {pred_body}"
    preds = pred_body["predictions"]
    for p, e in zip(preds, expected):
        assert abs(p - e) < 0.5, f"Prediction mismatch: got {p}, expected {e}"

    print(
        f"   OK: task_id={task_id} | TS-1 R2={results['metrics']['r2']:.5f}, "
        f"RMSE={results['metrics']['rmse']:.4f} | "
        f"preds={[round(p, 3) for p in preds]} (expected {[round(e, 3) for e in expected]})"
    )

    if args.visualize:
        print("6. Rendering plots and summary tables via scripts/visualize_task.py ...")
        subprocess.run(
            [
                sys.executable,
                "scripts/visualize_task.py",
                "--api-url",
                api,
                "--task-id",
                task_id,
                "--token",
                demo_token,
            ],
            check=True,
        )

    print("\nALL LIVE DOCKER INTEGRATION CHECKS PASSED.")


if __name__ == "__main__":
    main()
