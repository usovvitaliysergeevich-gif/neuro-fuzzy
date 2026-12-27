"""Controlled experiment demonstrating ANFIS overfitting.

The training set is intentionally very small (8 observations) and contains
measurement noise. Validation data are independently sampled from the same
distribution. This makes the gap between memorization and generalization
visible; it is a didactic stress test, not a claim about real geophysical data.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from neuro_fuzzy_service.core.network import FuzzyNeuralNetwork
from neuro_fuzzy_service.core.metrics import mae, mse, r2_score, rmse


def make_dataset(n: int, seed: int, noise_std: float = 0.15):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.0, 1.0, size=(n, 4))
    clean = (
        np.sin(2.2 * x[:, 0])
        + 0.5 * x[:, 1] * x[:, 2]
        + 0.25 * x[:, 3] ** 2
    )
    noisy = clean + rng.normal(0.0, noise_std, size=n)
    return x, noisy.reshape(-1, 1), clean.reshape(-1, 1)


def _mse(prediction: np.ndarray, target: np.ndarray) -> float:
    return float(np.mean((prediction - target) ** 2))


def run_configuration(
    nodes_per_input: int,
    *,
    seed: int = 123,
    epochs: int = 1200,
    learning_rate: float = 0.3,
    n_train: int = 8,
    n_validation: int = 200,
):
    """Train a model and return per-epoch train/validation metrics.

    The validation set is never used in backward/update calls.
    """
    x_train, y_train, _ = make_dataset(n_train, seed)
    x_val, y_val, y_val_clean = make_dataset(n_validation, seed + 1)
    # The test set is generated independently and is not used for checkpoint selection.
    x_test, y_test, y_test_clean = make_dataset(n_validation, seed + 2)

    np.random.seed(seed)
    model = FuzzyNeuralNetwork(
        input_dim=4,
        nodes_per_input=nodes_per_input,
        output_dim=1,
    )

    history = []
    best_val = float("inf")
    best_epoch = 0
    best_state = None

    for epoch in range(epochs + 1):
        train_prediction = model.forward(x_train)
        val_prediction = model.forward(x_val)

        train_mse = _mse(train_prediction, y_train)
        val_mse = _mse(val_prediction, y_val)
        val_clean_mse = _mse(val_prediction, y_val_clean)

        history.append({
            "epoch": epoch,
            "train_mse": train_mse,
            "validation_mse": val_mse,
            "validation_clean_mse": val_clean_mse,
        })

        if val_mse < best_val:
            best_val = val_mse
            best_epoch = epoch
            best_state = (
                model.fuzz.c.copy(),
                model.fuzz.sigma.copy(),
                model.output.p.copy(),
            )

        if epoch < epochs:
            # Only training data participate in parameter updates.
            model.backward(
                x_train,
                train_prediction - y_train,
                lr=learning_rate,
            )

    # Keep both the last-epoch result (to expose overfitting) and a restored
    # best-validation checkpoint (the model selected by early stopping).
    final_state = (
        model.fuzz.c.copy(),
        model.fuzz.sigma.copy(),
        model.output.p.copy(),
    )
    assert best_state is not None
    model.fuzz.c, model.fuzz.sigma, model.output.p = (
        best_state[0].copy(),
        best_state[1].copy(),
        best_state[2].copy(),
    )
    best_test_prediction = model.forward(x_test)
    test_metrics = {
        "mse": mse(y_test, best_test_prediction),
        "rmse": rmse(y_test, best_test_prediction),
        "mae": mae(y_test, best_test_prediction),
        "r2": r2_score(y_test, best_test_prediction),
        "clean_mse": mse(y_test_clean, best_test_prediction),
    }

    return {
        "nodes_per_input": nodes_per_input,
        "rules": nodes_per_input ** 4,
        "history": history,
        "best_epoch": best_epoch,
        "best_validation_mse": best_val,
        "final_train_mse": history[-1]["train_mse"],
        "final_validation_mse": history[-1]["validation_mse"],
        "final_validation_clean_mse": history[-1]["validation_clean_mse"],
        "best_model": model,
        "best_test_metrics": test_metrics,
        "final_state": final_state,
    }


def write_outputs(results, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)
    # Persist the parameters restored from the best validation epoch.
    for result in results:
        model_path = output_dir / f'best_model_{result["nodes_per_input"]}mf.npz'
        result["best_model"].save(str(model_path))

    csv_path = output_dir / "overfitting_results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "nodes_per_input",
                "rules",
                "epoch",
                "train_mse",
                "validation_mse",
                "validation_clean_mse",
            ],
        )
        writer.writeheader()
        for result in results:
            for row in result["history"]:
                writer.writerow({
                    "nodes_per_input": result["nodes_per_input"],
                    "rules": result["rules"],
                    **row,
                })

    plot_path = output_dir / "overfitting_curve.png"
    try:
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(10, 6))
        for result in results:
            epochs = [row["epoch"] for row in result["history"]]
            train = [row["train_mse"] for row in result["history"]]
            validation = [row["validation_mse"] for row in result["history"]]
            label = f'{result["nodes_per_input"]} MF/input ({result["rules"]} rules)'
            ax.plot(epochs, train, label=f"Train — {label}")
            ax.plot(epochs, validation, linestyle="--", label=f"Validation — {label}")
            ax.axvline(result["best_epoch"], linestyle=":", alpha=0.6)
        ax.set_title("ANFIS: training and validation MSE")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("MSE")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(plot_path, dpi=160)
        plt.close(fig)
    except ImportError:
        plot_path = None

    report_path = output_dir / "overfitting_report.md"
    lines = [
        "# Проверка переобучения",
        "",
        "Эксперимент использует искусственную четырёхмерную задачу и намеренно малую",
        "обучающую выборку (8 наблюдений) с шумом. Валидационная выборка (200",
        "наблюдений) независимо сгенерирована из того же распределения. Валидация",
        "не используется для обновления параметров.",
        "",
        "Целевая зависимость без шума:",
        "`sin(2.2*x1) + 0.5*x2*x3 + 0.25*x4**2`.",
        "",
        "| Функций принадлежности на вход | Правил | Лучшая эпоха | Лучшая val MSE | Финальная train MSE | Финальная val MSE | Test MSE | Test RMSE | Test MAE | Test R² |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for result in results:
        lines.append(
            f'| {result["nodes_per_input"]} | {result["rules"]} | '
            f'{result["best_epoch"]} | {result["best_validation_mse"]:.6f} | '
            f'{result["final_train_mse"]:.6f} | '
            f'{result["final_validation_mse"]:.6f} | '
            f'{result["best_test_metrics"]["mse"]:.6f} | '
            f'{result["best_test_metrics"]["rmse"]:.6f} | '
            f'{result["best_test_metrics"]["mae"]:.6f} | '
            f'{result["best_test_metrics"]["r2"]:.6f} |'
        )
    lines += [
        "",
        "## Интерпретация",
        "",
        "Признак переобучения: после лучшей эпохи ошибка обучения продолжает",
        "снижаться, а ошибка валидации растёт. Для выбора модели следует сохранять",
        "параметры на эпохе с минимальной validation MSE (early stopping).",
        "Отдельная test-выборка генерируется независимо и используется только",
        "один раз для итоговой оценки выбранной модели. Test MSE/RMSE/MAE и R²",
        "показывают качество обобщения; R² может быть отрицательным.",
        "",
        "Это контролируемый учебный эксперимент, а не оценка качества на реальных",
        "геофизических данных. Малый размер train специально усиливает риск",
        "переобучения.",
    ]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return csv_path, plot_path, report_path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/overfitting"))
    args = parser.parse_args()

    results = [
        run_configuration(nodes_per_input=2),
        run_configuration(nodes_per_input=3),
    ]
    paths = write_outputs(results, args.output_dir)
    for result in results:
        print(
            f'MF/input={result["nodes_per_input"]}, rules={result["rules"]}, '
            f'best_epoch={result["best_epoch"]}, '
            f'best_val_MSE={result["best_validation_mse"]:.6f}, '
            f'test_MSE={result["best_test_metrics"]["mse"]:.6f}, '
            f'test_RMSE={result["best_test_metrics"]["rmse"]:.6f}, '
            f'test_MAE={result["best_test_metrics"]["mae"]:.6f}, '
            f'test_R2={result["best_test_metrics"]["r2"]:.6f}'
        )
    for path in paths:
        print(path if path is not None else "matplotlib unavailable; plot skipped")


if __name__ == "__main__":
    main()
