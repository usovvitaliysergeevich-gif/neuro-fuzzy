"""Demonstrate CSV ingestion, splitting, scaling and ANFIS training."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from neuro_fuzzy_service.data import StandardScaler, load_csv_dataset, split_dataset
from neuro_fuzzy_service.core.network import FuzzyNeuralNetwork
from neuro_fuzzy_service.core.metrics import mae, mse, r2_score, rmse


def create_demo_csv(path: Path, n_samples: int = 240, seed: int = 2026) -> None:
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1.0, 1.0, size=(n_samples, 4))
    clean = (
        np.sin(1.5 * X[:, 0])
        + 0.4 * X[:, 1] * X[:, 2]
        + 0.2 * X[:, 3] ** 2
    )
    y = clean + rng.normal(0.0, 0.05, size=n_samples)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["x1", "x2", "x3", "x4", "target"])
        writer.writerows(
            [*row.tolist(), float(target)]
            for row, target in zip(X, y)
        )


def run_workflow(
    csv_path: Path,
    output_dir: Path,
    *,
    feature_columns=("x1", "x2", "x3", "x4"),
    target_columns=("target",),
    delimiter=",",
    epochs: int = 400,
    lr: float = 0.03,
):
    dataset = load_csv_dataset(
        csv_path,
        feature_columns=feature_columns,
        target_columns=target_columns,
        delimiter=delimiter,
    )
    partitions = split_dataset(
        dataset.X, dataset.y,
        train_fraction=0.70,
        validation_fraction=0.15,
        test_fraction=0.15,
        random_state=17,
    )
    X_train, y_train = partitions["train"]
    X_val, y_val = partitions["validation"]
    X_test, y_test = partitions["test"]

    scaler = StandardScaler().fit(X_train)
    X_train_scaled = scaler.transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    np.random.seed(17)
    model = FuzzyNeuralNetwork(
        input_dim=X_train_scaled.shape[1],
        nodes_per_input=2,
        output_dim=y_train.shape[1],
    )
    best_val = float("inf")
    best_epoch = 0
    best_state = None
    history = []

    for epoch in range(epochs):
        train_prediction = model.forward(X_train_scaled)
        model.backward(
            X_train_scaled,
            train_prediction - y_train,
            lr=lr,
        )
        train_mse = mse(y_train, model.forward(X_train_scaled))
        val_prediction = model.forward(X_val_scaled)
        val_mse = mse(y_val, val_prediction)
        history.append((epoch + 1, train_mse, val_mse))
        if val_mse < best_val:
            best_val = val_mse
            best_epoch = epoch + 1
            best_state = (
                model.fuzz.c.copy(),
                model.fuzz.sigma.copy(),
                model.output.p.copy(),
            )

    if best_state is None:
        raise RuntimeError("Training did not produce a model checkpoint")
    model.fuzz.c, model.fuzz.sigma, model.output.p = (
        best_state[0], best_state[1], best_state[2]
    )
    test_prediction = model.forward(X_test_scaled)
    metrics = {
        "mse": mse(y_test, test_prediction),
        "rmse": rmse(y_test, test_prediction),
        "mae": mae(y_test, test_prediction),
        "r2": r2_score(y_test, test_prediction),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    model.save(str(output_dir / "demo_model.npz"))
    np.savez(
        output_dir / "scaler.npz",
        mean=scaler.mean_,
        scale=scaler.scale_,
    )
    with (output_dir / "history.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(["epoch", "train_mse", "validation_mse"])
        writer.writerows(history)

    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(9, 5))
        epochs_axis = [row[0] for row in history]
        ax.plot(epochs_axis, [row[1] for row in history], label="Train MSE")
        ax.plot(epochs_axis, [row[2] for row in history], label="Validation MSE")
        ax.set_title("Обучение ANFIS по CSV-данным")
        ax.set_xlabel("Эпоха")
        ax.set_ylabel("MSE")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(output_dir / "learning_curve.png", dpi=160)
        plt.close(fig)
    except ImportError:
        pass

    report = [
        "# CSV workflow",
        "",
        f"- CSV: `{csv_path.name}`",
        f"- Rows: {dataset.X.shape[0]}",
        f"- Features: {', '.join(dataset.feature_names)}",
        f"- Target: {', '.join(dataset.target_names)}",
        f"- Split: train={len(X_train)}, validation={len(X_val)}, test={len(X_test)}",
        "- StandardScaler fitted on training features only.",
        "- Validation and test partitions are transformed with the same training scaler.",
        f"- Best validation epoch: {best_epoch}",
        f"- Best validation MSE: {best_val:.6f}",
        "",
        "## Test metrics (held-out test partition)",
        "",
        "| Metric | Value |",
        "|---|---:|",
        *[f"| {name.upper()} | {value:.6f} |" for name, value in metrics.items()],
        "",
        "The dataset is synthetic and is used only to verify the CSV workflow.",
        "",
        "For inference on new rows, load the model with `FuzzyNeuralNetwork.load`,",
        "restore the scaler with `StandardScaler.from_parameters(mean, scale)`",
        "from `scaler.npz`, transform the feature matrix, then call `model.forward(X_scaled)`.",
    ]
    (output_dir / "report.md").write_text("\n".join(report), encoding="utf-8")
    return {
        "rows": dataset.X.shape[0],
        "split": (len(X_train), len(X_val), len(X_test)),
        "best_epoch": best_epoch,
        "best_validation_mse": best_val,
        "test_metrics": metrics,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/csv_workflow"))
    parser.add_argument("--features", default="x1,x2,x3,x4",
                        help="Comma-separated input column names")
    parser.add_argument("--target", default="target",
                        help="Comma-separated target column names")
    parser.add_argument("--delimiter", default=",",
                        help="CSV field separator, e.g. ',' or ';'")
    parser.add_argument("--epochs", type=int, default=400)
    parser.add_argument("--lr", type=float, default=0.03)
    args = parser.parse_args()

    csv_path = args.csv or args.output_dir / "demo_geophysical_data.csv"
    if args.csv is None:
        create_demo_csv(csv_path)
    result = run_workflow(
        csv_path,
        args.output_dir,
        feature_columns=tuple(name.strip() for name in args.features.split(",") if name.strip()),
        target_columns=tuple(name.strip() for name in args.target.split(",") if name.strip()),
        delimiter=args.delimiter,
        epochs=args.epochs,
        lr=args.lr,
    )
    print(result)


if __name__ == "__main__":
    main()
