"""Standalone utility to render plots and summary tables from ANFIS API JSON payloads.

Examples:
    # Using a Keycloak JWT token
    python scripts/visualize_task.py --task-id <UUID> --token <JWT>

    # Requesting a token from local Keycloak automatically
    python scripts/visualize_task.py --task-id <UUID> --username demo --password demo-change-me

    # Offline rendering from saved JSON files
    python scripts/visualize_task.py --results-file results.json --rules-file rules.json
"""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
from typing import Any
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _http_json(url: str, headers: dict[str, str] | None = None, form_data: dict[str, str] | None = None) -> dict[str, Any]:
    req_headers = dict(headers or {})
    data = None
    if form_data is not None:
        data = urlencode(form_data).encode("utf-8")
        req_headers.setdefault("Content-Type", "application/x-www-form-urlencoded")
    request = Request(url, data=data, headers=req_headers)
    with urlopen(request, timeout=20) as response:
        return json.loads(response.read().decode("utf-8"))


def fetch_keycloak_token(
    keycloak_url: str,
    realm: str,
    client_id: str,
    username: str,
    password: str,
) -> str:
    token_url = f"{keycloak_url.rstrip('/')}/realms/{realm}/protocol/openid-connect/token"
    payload = _http_json(
        token_url,
        form_data={
            "grant_type": "password",
            "client_id": client_id,
            "username": username,
            "password": password,
        },
    )
    return str(payload["access_token"])


def fetch_task_payloads(
    api_url: str,
    task_id: str,
    token: str | None = None,
    user_id: str | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    headers: dict[str, str] = {"Accept": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    elif user_id:
        headers["X-User-ID"] = user_id

    base = api_url.rstrip("/")
    results = _http_json(f"{base}/api/v1/tasks/{task_id}/results", headers=headers)
    rules = _http_json(f"{base}/api/v1/tasks/{task_id}/rules", headers=headers)
    return results, rules


def plot_learning_curve(results: dict[str, Any], output_path: Path) -> Path | None:
    history = results.get("history") or {}
    epochs = history.get("epochs") or []
    train_loss = history.get("train_loss") or []
    val_loss = history.get("val_loss") or []
    if not epochs or not train_loss:
        return None

    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.plot(epochs, train_loss, label="Train MSE", linewidth=1.8)
    if val_loss and len(val_loss) == len(epochs):
        ax.plot(epochs, val_loss, label="Validation MSE", linewidth=1.8)

    best_epoch = results.get("best_epoch")
    if best_epoch:
        ax.axvline(
            best_epoch,
            color="tab:green",
            linestyle="--",
            linewidth=1.2,
            label=f"Best epoch ({best_epoch})",
        )

    order = results.get("sugeno_order", 0)
    ax.set_title(f"ANFIS (TS-{order}) Learning Curve")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("MSE")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def plot_actual_vs_predicted(results: dict[str, Any], output_path: Path) -> Path | None:
    preds_block = results.get("test_predictions") or {}
    y_true_raw = preds_block.get("y_true") or []
    y_pred_raw = preds_block.get("y_pred") or []
    if not y_true_raw or not y_pred_raw:
        return None

    y_true = np.asarray(y_true_raw, dtype=float)
    y_pred = np.asarray(y_pred_raw, dtype=float)
    if y_true.ndim == 1:
        y_true = y_true.reshape(-1, 1)
    if y_pred.ndim == 1:
        y_pred = y_pred.reshape(-1, 1)

    n_targets = y_true.shape[1]
    target_names = results.get("target_columns") or []
    metrics = results.get("metrics") or {}

    fig, axes = plt.subplots(1, n_targets, figsize=(5.6 * n_targets, 4.8), squeeze=False)
    for idx in range(n_targets):
        ax = axes[0, idx]
        yt = y_true[:, idx]
        yp = y_pred[:, idx]
        lo = float(min(yt.min(), yp.min()))
        hi = float(max(yt.max(), yp.max()))
        pad = (hi - lo) * 0.06 if hi > lo else 1.0

        ax.scatter(yt, yp, alpha=0.82, edgecolors="black", linewidths=0.45, label="Test points")
        ax.plot([lo - pad, hi + pad], [lo - pad, hi + pad], "r--", linewidth=1.3, label="Ideal (y = x)")

        target_name = target_names[idx] if idx < len(target_names) else f"y{idx + 1}"
        ax.set_title(f"Actual vs Predicted ({target_name})")
        ax.set_xlabel("Actual")
        ax.set_ylabel("Predicted")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left")

        if n_targets == 1 and metrics:
            stats = (
                f"R2 = {metrics.get('r2', float('nan')):.4f}\n"
                f"RMSE = {metrics.get('rmse', float('nan')):.4f}\n"
                f"MAE = {metrics.get('mae', float('nan')):.4f}"
            )
            ax.text(
                0.97,
                0.05,
                stats,
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                fontsize=9,
                bbox={"boxstyle": "round,pad=0.35", "facecolor": "white", "alpha": 0.85},
            )

    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)
    return output_path


def plot_membership_functions(
    results: dict[str, Any],
    rules_payload: dict[str, Any] | None,
    output_path: Path,
) -> Path | None:
    if not rules_payload:
        return None
    rules = rules_payload.get("rules") or []
    if not rules:
        return None

    mfs_by_feature: dict[int, dict[int, tuple[float, float]]] = {}
    for rule in rules:
        for ant in rule.get("antecedents") or []:
            f_idx = int(ant["input_feature"]) - 1
            mf_idx = int(ant["mf_index"])
            mfs_by_feature.setdefault(f_idx, {})[mf_idx] = (
                float(ant["center"]),
                float(ant["sigma"]),
            )
    if not mfs_by_feature:
        return None

    scaler = rules_payload.get("scaler") or {}
    means = scaler.get("mean")
    scales = scaler.get("scale")
    feature_names = (
        rules_payload.get("feature_columns")
        or results.get("feature_columns")
        or []
    )

    n_features = len(mfs_by_feature)
    fig, axes = plt.subplots(n_features, 1, figsize=(7.2, 2.7 * n_features), squeeze=False)
    for row, f_idx in enumerate(sorted(mfs_by_feature)):
        ax = axes[row, 0]
        use_raw = (
            means is not None
            and scales is not None
            and f_idx < len(means)
            and f_idx < len(scales)
            and float(scales[f_idx]) > 0
        )
        plotted = []
        for mf_idx, (center, sigma) in sorted(mfs_by_feature[f_idx].items()):
            if use_raw:
                c_val = center * float(scales[f_idx]) + float(means[f_idx])
                s_val = sigma * float(scales[f_idx])
            else:
                c_val, s_val = center, sigma
            plotted.append((mf_idx, c_val, s_val))

        x_min = min(c - 3.0 * s for _, c, s in plotted)
        x_max = max(c + 3.0 * s for _, c, s in plotted)
        xs = np.linspace(x_min, x_max, 300)
        for mf_idx, c_val, s_val in plotted:
            mu = np.exp(-0.5 * ((xs - c_val) / max(s_val, 1e-6)) ** 2)
            ax.plot(xs, mu, linewidth=1.7, label=f"MF {mf_idx} (c={c_val:.2f}, sigma={s_val:.2f})")

        fname = feature_names[f_idx] if f_idx < len(feature_names) else f"x{f_idx + 1}"
        unit_label = "original scale" if use_raw else "standardized"
        ax.set_xlabel(f"{fname} ({unit_label})")
        ax.set_ylabel("Membership")
        ax.set_ylim(-0.05, 1.08)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="best")

    fig.suptitle("Learned Gaussian Membership Functions", y=1.01)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


def write_summary_tables(
    results: dict[str, Any],
    rules_payload: dict[str, Any] | None,
    output_dir: Path,
    max_rules_in_md: int = 20,
) -> tuple[Path, Path]:
    metrics = results.get("metrics") or {}
    split = results.get("split") or {}

    csv_path = output_dir / "metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["metric", "value"])
        writer.writerow(["task_id", results.get("task_id", "")])
        writer.writerow(["sugeno_order", results.get("sugeno_order", 0)])
        writer.writerow(["best_epoch", results.get("best_epoch", 0)])
        writer.writerow(["rules_count", results.get("rules_count", 0)])
        for key in ("train", "validation", "test"):
            if key in split:
                writer.writerow([f"split_{key}", split[key]])
        for key in ("mse", "rmse", "mae", "r2"):
            if key in metrics:
                writer.writerow([key, f"{float(metrics[key]):.6f}"])

    md_lines = [
        f"# ANFIS Task Report (`{results.get('task_id', 'unknown')}`)",
        "",
        "## Model Configuration & Split",
        "",
        "| Parameter | Value |",
        "| :--- | :--- |",
        f"| Takagi-Sugeno order | TS-{results.get('sugeno_order', 0)} |",
        f"| Features | {', '.join(results.get('feature_columns') or [])} |",
        f"| Targets | {', '.join(results.get('target_columns') or [])} |",
        f"| Rules count | {results.get('rules_count', 0)} |",
        f"| Best epoch | {results.get('best_epoch', 0)} |",
        f"| Split (train / val / test) | {split.get('train', 0)} / {split.get('validation', 0)} / {split.get('test', 0)} |",
        "",
        "## Test Metrics",
        "",
        "| Metric | Value |",
        "| :--- | ---: |",
    ]
    for key, label in (("mse", "MSE"), ("rmse", "RMSE"), ("mae", "MAE"), ("r2", "R2")):
        if key in metrics:
            md_lines.append(f"| {label} | {float(metrics[key]):.6f} |")

    rules = (rules_payload or {}).get("rules") or []
    if rules:
        md_lines.extend(["", f"## Extracted Rules (showing {min(len(rules), max_rules_in_md)} of {len(rules)})", ""])
        for rule in rules[:max_rules_in_md]:
            md_lines.append(f"{rule['rule_index']}. `{rule['rule_text']}`")

    md_path = output_dir / "summary.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return csv_path, md_path


def render_task_report(
    results: dict[str, Any],
    rules_payload: dict[str, Any] | None,
    output_dir: Path,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    generated: dict[str, Path] = {}

    lc = plot_learning_curve(results, output_dir / "learning_curve.png")
    if lc is not None:
        generated["learning_curve"] = lc

    scatter = plot_actual_vs_predicted(results, output_dir / "actual_vs_predicted.png")
    if scatter is not None:
        generated["actual_vs_predicted"] = scatter

    mfs = plot_membership_functions(results, rules_payload, output_dir / "membership_functions.png")
    if mfs is not None:
        generated["membership_functions"] = mfs

    csv_path, md_path = write_summary_tables(results, rules_payload, output_dir)
    generated["metrics_csv"] = csv_path
    generated["summary_md"] = md_path
    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Render plots and tables for a completed ANFIS task.")
    parser.add_argument("--api-url", default="http://localhost:8000", help="Base URL of neuro-fuzzy-api")
    parser.add_argument("--task-id", help="Completed task UUID to fetch from the API")
    parser.add_argument("--token", default=os.getenv("NF_TOKEN"), help="Keycloak Bearer token (or env NF_TOKEN)")
    parser.add_argument("--user-id", help="X-User-ID header for local mode (INFRA_ENABLED=false)")
    parser.add_argument("--keycloak-url", default="http://localhost:8081", help="Keycloak base URL")
    parser.add_argument("--realm", default="neuro-fuzzy", help="Keycloak realm")
    parser.add_argument("--client-id", default="neuro-fuzzy-cli", help="Keycloak client_id")
    parser.add_argument("--username", help="Keycloak username for password grant")
    parser.add_argument("--password", help="Keycloak password for password grant")
    parser.add_argument("--results-file", type=Path, help="Offline JSON file from /results")
    parser.add_argument("--rules-file", type=Path, help="Offline JSON file from /rules")
    parser.add_argument("--output-dir", type=Path, help="Directory for generated plots and tables")
    args = parser.parse_args()

    if args.results_file:
        results = json.loads(args.results_file.read_text(encoding="utf-8"))
        rules_payload = (
            json.loads(args.rules_file.read_text(encoding="utf-8"))
            if args.rules_file
            else None
        )
        task_label = str(results.get("task_id") or args.results_file.stem)
    else:
        if not args.task_id:
            parser.error("Either --task-id or --results-file is required")
        token = args.token
        if not token and args.username and args.password:
            token = fetch_keycloak_token(
                args.keycloak_url, args.realm, args.client_id, args.username, args.password
            )
        results, rules_payload = fetch_task_payloads(
            args.api_url, args.task_id, token=token, user_id=args.user_id
        )
        task_label = args.task_id

    output_dir = args.output_dir or (Path("artifacts") / "plots" / task_label)
    generated = render_task_report(results, rules_payload, output_dir)
    for key, path in generated.items():
        print(f"[{key}] {path}")


if __name__ == "__main__":
    main()
