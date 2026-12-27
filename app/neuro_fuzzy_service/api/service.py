"""Application service coordinating dataset preparation and ANFIS training workflows."""
from __future__ import annotations

import asyncio
import json
from pathlib import Path
from uuid import UUID

import numpy as np

from app.neuro_fuzzy_service.core.metrics import mae, mse, r2_score, rmse
from app.neuro_fuzzy_service.core.network import FuzzyNeuralNetwork
from app.neuro_fuzzy_service.data import StandardScaler, load_csv_dataset, split_dataset
from .infrastructure import infra
from .storage import store

MAX_TEST_PREDICTION_POINTS = 1000


class TrainingCancelled(Exception):
    """Raised when a user requests cancellation of an active training job."""


def _serialize_test_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, list[list[float]]]:
    true_arr = np.asarray(y_true, dtype=float)
    pred_arr = np.asarray(y_pred, dtype=float)
    if true_arr.ndim == 1:
        true_arr = true_arr.reshape(-1, 1)
    if pred_arr.ndim == 1:
        pred_arr = pred_arr.reshape(-1, 1)

    if len(true_arr) > MAX_TEST_PREDICTION_POINTS:
        idx = np.linspace(0, len(true_arr) - 1, MAX_TEST_PREDICTION_POINTS, dtype=int)
        true_arr = true_arr[idx]
        pred_arr = pred_arr[idx]

    return {
        "y_true": [[float(v) for v in row] for row in true_arr],
        "y_pred": [[float(v) for v in row] for row in pred_arr],
    }


def _train_sync(
    task_id: UUID,
    dataset: dict,
    config: dict,
    output_dir: Path,
    progress_callback=None,
    cancel_check=None,
) -> dict:
    data = load_csv_dataset(
        dataset["path"],
        feature_columns=config["feature_columns"],
        target_columns=config["target_columns"],
        delimiter=",",
    )
    partitions = split_dataset(
        data.X,
        data.y,
        train_fraction=config["train_fraction"],
        validation_fraction=config["validation_fraction"],
        test_fraction=config["test_fraction"],
        random_state=config["random_state"],
    )
    X_train, y_train = partitions["train"]
    X_val, y_val = partitions["validation"]
    X_test, y_test = partitions["test"]

    scaler = StandardScaler().fit(X_train)
    X_train = scaler.transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    sugeno_order = int(config.get("sugeno_order", 0))
    np.random.seed(config["random_state"])
    model = FuzzyNeuralNetwork(
        input_dim=X_train.shape[1],
        nodes_per_input=config["nodes_per_input"],
        output_dim=y_train.shape[1],
        sugeno_order=sugeno_order,
    )

    best_val = float("inf")
    best_epoch = 0
    best_state = None
    history_epochs: list[int] = []
    history_train_loss: list[float] = []
    history_val_loss: list[float] = []

    for epoch in range(1, config["epochs"] + 1):
        if cancel_check is not None and cancel_check():
            raise TrainingCancelled("Training cancelled by user")

        if sugeno_order == 1:
            used_lse = model.fit_consequents(X_train, y_train, l2_reg=1e-2)
            prediction = model.forward(X_train)
            model.backward(
                X_train,
                prediction - y_train,
                config["learning_rate"],
                update_consequents=not used_lse,
            )
            if used_lse:
                model.fit_consequents(X_train, y_train, l2_reg=1e-2)
        else:
            prediction = model.forward(X_train)
            model.backward(X_train, prediction - y_train, config["learning_rate"])

        train_loss = mse(y_train, model.forward(X_train))
        val_loss = mse(y_val, model.forward(X_val))
        history_epochs.append(epoch)
        history_train_loss.append(float(train_loss))
        history_val_loss.append(float(val_loss))

        if val_loss < best_val:
            best_val = val_loss
            best_epoch = epoch
            best_state = (
                model.fuzz.c.copy(),
                model.fuzz.sigma.copy(),
                model.output.p.copy(),
            )
        store.put_task(task_id, {"current_epoch": epoch})
        if progress_callback is not None and (epoch == 1 or epoch % 10 == 0 or epoch == config["epochs"]):
            progress_callback(epoch)

    if best_state is None:
        raise RuntimeError("Training did not produce a validation checkpoint")
    model.fuzz.c, model.fuzz.sigma, model.output.p = best_state

    predictions = model.forward(X_test)
    metrics = {
        "mse": mse(y_test, predictions),
        "rmse": rmse(y_test, predictions),
        "mae": mae(y_test, predictions),
        "r2": r2_score(y_test, predictions),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    model_path = output_dir / f"{task_id}.npz"
    scaler_path = output_dir / f"{task_id}_scaler.npz"
    model.save(str(model_path))
    np.savez(scaler_path, mean=scaler.mean_, scale=scaler.scale_)

    metadata = {
        "task_id": str(task_id),
        "dataset_id": str(dataset["dataset_id"]),
        "sugeno_order": sugeno_order,
        "feature_columns": data.feature_names,
        "target_columns": data.target_names,
        "best_epoch": best_epoch,
        "best_validation_mse": best_val,
        "rules_count": int(model.rule.n_rules),
        "split": {
            "train": len(partitions["train"][0]),
            "validation": len(partitions["validation"][0]),
            "test": len(partitions["test"][0]),
        },
        "metrics": metrics,
        "history": {
            "epochs": history_epochs,
            "train_loss": history_train_loss,
            "val_loss": history_val_loss,
        },
        "test_predictions": _serialize_test_predictions(y_test, predictions),
        "scaler": {
            "mean": [float(v) for v in scaler.mean_],
            "scale": [float(v) for v in scaler.scale_],
        },
        "model_path": str(model_path),
        "scaler_path": str(scaler_path),
        "rules": model.extract_rules(),
    }
    (output_dir / f"{task_id}.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return metadata


async def run_training(task_id: UUID, dataset: dict, config: dict, cancel_check=None) -> None:
    # A local task may be cancelled while still pending, before BackgroundTasks
    # begins executing it. Do not overwrite that terminal state with "training".
    existing = store.get_task(task_id, dataset.get("owner_id", ""))
    if existing and existing.get("status") == "cancelled":
        return
    initial = {
        "status": "training",
        "current_epoch": 0,
        "total_epochs": config["epochs"],
        "error": None,
    }
    store.put_task(task_id, initial)
    await infra.update_task(task_id, initial)
    await infra.publish(f"training.progress.{task_id}", {
        "task_id": str(task_id),
        "status": "training",
        "current_epoch": 0,
        "total_epochs": config["epochs"],
    })
    try:
        loop = asyncio.get_running_loop()

        def persist_progress(epoch: int) -> None:
            update = {
                "status": "training",
                "current_epoch": epoch,
                "total_epochs": config["epochs"],
            }

            async def publish_progress():
                await infra.update_task(task_id, update)
                await infra.publish(f"training.progress.{task_id}", {
                    "task_id": str(task_id),
                    **update,
                })

            future = asyncio.run_coroutine_threadsafe(publish_progress(), loop)
            future.result(timeout=15)

        def check_cancelled() -> bool:
            if cancel_check is not None:
                future = asyncio.run_coroutine_threadsafe(cancel_check(), loop)
                return bool(future.result(timeout=10))
            if not infra.enabled:
                return store.is_cancel_requested(task_id)
            return False

        result = await asyncio.to_thread(
            _train_sync,
            task_id,
            dataset,
            config,
            store.models_dir,
            persist_progress if infra.enabled else None,
            check_cancelled,
        )
        await infra.save_model_artifacts(task_id, result)
        completed = {"status": "completed", "result": result}
        store.put_task(task_id, completed)
        await infra.update_task(task_id, completed)
        await infra.publish(f"training.progress.{task_id}", {
            "task_id": str(task_id),
            "status": "completed",
            "best_epoch": result["best_epoch"],
            "metrics": result["metrics"],
        })
    except TrainingCancelled as exc:
        cancelled = {"status": "cancelled", "error": str(exc)}
        store.put_task(task_id, cancelled)
        await infra.update_task(task_id, cancelled)
        await infra.publish(f"training.progress.{task_id}", {
            "task_id": str(task_id),
            "status": "cancelled",
        })
    except Exception as exc:
        failed = {"status": "failed", "error": str(exc)}
        store.put_task(task_id, failed)
        await infra.update_task(task_id, failed)
        await infra.publish(f"training.progress.{task_id}", {
            "task_id": str(task_id),
            "status": "failed",
            "error": str(exc),
        })
