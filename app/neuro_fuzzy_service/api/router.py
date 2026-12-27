"""REST endpoints for CSV upload, ANFIS training and result retrieval."""
from __future__ import annotations

from pathlib import Path
import asyncio
import ipaddress
import socket
from urllib.parse import urlparse, unquote, quote
from urllib.request import Request, urlopen, build_opener, HTTPRedirectHandler
from uuid import UUID, uuid4

import numpy as np
from fastapi import APIRouter, BackgroundTasks, Depends, File, HTTPException, UploadFile
from .auth import Principal, get_current_principal
from fastapi.responses import FileResponse, Response

from ..core.network import FuzzyNeuralNetwork
from .schemas import (
    DatasetUploadResponse, TrainingAcceptedResponse, TrainingRequest,
    TaskStatusResponse, TrainingResultsResponse, DatasetRenameRequest, DatasetURLRequest,
    AnfisPredictRequest,
)
from .service import run_training
from .storage import store, MAX_DATASET_BYTES
from .infrastructure import infra

router = APIRouter(prefix="/api/v1", tags=["ANFIS workflow"])


async def _get_dataset(dataset_id: UUID, owner_id: str):
    if infra.enabled:
        # Persistent metadata is authoritative; never fall back to stale process memory.
        return await infra.get_dataset(dataset_id, owner_id, store)
    return store.get_dataset(dataset_id, owner_id)


async def _get_task(task_id: UUID, owner_id: str):
    if infra.enabled:
        return await infra.get_task(task_id, owner_id)
    return store.get_task(task_id, owner_id)


def _fetch_external_dataset(url: str) -> tuple[bytes, str]:
    """Fetch a public HTTP(S) dataset while rejecting private/local destinations."""
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
        raise ValueError("URL must be a public HTTP(S) URL")
    try:
        addresses = socket.getaddrinfo(parsed.hostname, parsed.port or (443 if parsed.scheme == "https" else 80))
    except OSError as exc:
        raise ValueError("Could not resolve external URL host") from exc
    for address in addresses:
        ip = ipaddress.ip_address(address[4][0])
        if not ip.is_global:
            raise ValueError("External URL must not resolve to a private or local address")
    filename = Path(unquote(parsed.path)).name
    if Path(filename).suffix.lower() not in {".csv", ".xlsx"}:
        raise ValueError("External URL must point to a .csv or .xlsx file")
    class _NoRedirect(HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return None

    request = Request(url, headers={"User-Agent": "NeuroFuzzyDatasetService/1.0"})
    try:
        with build_opener(_NoRedirect).open(request, timeout=15) as response:
            if response.status != 200:
                raise ValueError(f"External server returned HTTP {response.status}")
            length = response.headers.get("Content-Length")
            if length and int(length) > MAX_DATASET_BYTES:
                raise ValueError("Dataset exceeds the 50 MB limit")
            content = response.read(MAX_DATASET_BYTES + 1)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError("Could not download dataset from external URL") from exc
    if len(content) > MAX_DATASET_BYTES:
        raise ValueError("Dataset exceeds the 50 MB limit")
    return content, filename


async def _save_and_persist_dataset(content: bytes, filename: str, owner_id: str) -> dict:
    record = store.save_dataset_bytes(content, filename, owner_id)
    try:
        await infra.save_dataset_metadata(record)
    except Exception:
        store.delete_dataset(record["dataset_id"], owner_id)
        raise
    return record


def _dataset_response(record: dict) -> dict:
    return {
        "dataset_id": record["dataset_id"], "filename": record["filename"],
        "size_bytes": record["size_bytes"], "columns": record["columns"],
        "rows": record["rows"],
    }


@router.post("/datasets/upload", response_model=DatasetUploadResponse, status_code=201)
async def upload_dataset(
    file: UploadFile = File(...),
    principal: Principal = Depends(get_current_principal),
):
    try:
        content = await file.read(MAX_DATASET_BYTES + 1)
        record = await _save_and_persist_dataset(content, file.filename or "dataset.csv", principal.subject)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return DatasetUploadResponse(**_dataset_response(record))


@router.post("/datasets/from-url", response_model=DatasetUploadResponse, status_code=201)
async def upload_dataset_from_url(
    request: DatasetURLRequest,
    principal: Principal = Depends(get_current_principal),
):
    try:
        content, filename = await asyncio.to_thread(_fetch_external_dataset, request.url)
        record = await _save_and_persist_dataset(content, filename, principal.subject)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return DatasetUploadResponse(**_dataset_response(record))


@router.get("/datasets")
async def list_datasets(principal: Principal = Depends(get_current_principal)):
    records = await infra.list_datasets(principal.subject, store)
    if records is None:
        records = store.list_datasets(principal.subject)
    return [_dataset_response(item) for item in records]


@router.get("/datasets/{dataset_id}")
async def get_dataset(
    dataset_id: UUID,
    principal: Principal = Depends(get_current_principal),
):
    record = await _get_dataset(dataset_id, principal.subject)
    if record is None:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return {
        **_dataset_response(record),
        "preview": store.preview_dataset(dataset_id, principal.subject, limit=100),
        "preview_limit": 100,
    }


@router.patch("/datasets/{dataset_id}")
async def rename_dataset(
    dataset_id: UUID,
    request: DatasetRenameRequest,
    principal: Principal = Depends(get_current_principal),
):
    try:
        if infra.enabled:
            # In persistent mode PostgreSQL is authoritative; update it before the cache.
            record = await infra.rename_dataset(dataset_id, principal.subject, request.filename, store)
        else:
            record = store.rename_dataset(dataset_id, principal.subject, request.filename)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if record is None:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return _dataset_response(record)


@router.delete("/datasets/{dataset_id}", status_code=204)
async def delete_dataset(
    dataset_id: UUID,
    principal: Principal = Depends(get_current_principal),
):
    if infra.enabled:
        # The durable repository owns deletion in production mode.
        deleted = await infra.delete_dataset(dataset_id, principal.subject, store)
    else:
        deleted = store.delete_dataset(dataset_id, principal.subject)
    if not deleted:
        raise HTTPException(status_code=404, detail="Dataset not found")
    return Response(status_code=204)


@router.get("/datasets/{dataset_id}/download")
async def download_dataset(
    dataset_id: UUID,
    format: str = "csv",
    principal: Principal = Depends(get_current_principal),
):
    try:
        if infra.enabled:
            # Confirm ownership/existence in PostgreSQL before serving cached bytes.
            record = await infra.get_dataset(dataset_id, principal.subject, store)
            if record is None:
                raise HTTPException(status_code=404, detail="Dataset not found")
        exported = store.export_dataset(dataset_id, principal.subject, format)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if exported is None:
        record = await _get_dataset(dataset_id, principal.subject)
        if record is None:
            raise HTTPException(status_code=404, detail="Dataset not found")
        exported = store.export_dataset(dataset_id, principal.subject, format)
    data, filename, media_type = exported
    return Response(
        content=data, media_type=media_type,
        headers={"Content-Disposition": f"attachment; filename*=UTF-8''{quote(filename)}"},
    )


@router.post("/networks/train", response_model=TrainingAcceptedResponse, status_code=202)
async def start_training(
    request: TrainingRequest,
    background_tasks: BackgroundTasks,
    principal: Principal = Depends(get_current_principal),
):
    owner_id = principal.subject
    dataset = await _get_dataset(request.dataset_id, owner_id)
    if dataset is None:
        raise HTTPException(status_code=404, detail="Dataset not found")
    columns = set(dataset["columns"])
    selected = request.feature_columns + request.target_columns
    if len(set(request.feature_columns)) != len(request.feature_columns):
        raise HTTPException(status_code=422, detail="Feature columns contain duplicates")
    if len(set(request.target_columns)) != len(request.target_columns):
        raise HTTPException(status_code=422, detail="Target columns contain duplicates")
    if set(request.feature_columns) & set(request.target_columns):
        raise HTTPException(status_code=422, detail="Feature and target columns must not overlap")
    missing = [column for column in selected if column not in columns]
    if missing:
        raise HTTPException(status_code=422, detail=f"CSV columns not found: {missing}")
    if abs(request.train_fraction + request.validation_fraction + request.test_fraction - 1.0) > 1e-8:
        raise HTTPException(status_code=422, detail="Split fractions must sum to 1.0")
    if dataset["rows"] < 10:
        raise HTTPException(status_code=422, detail="At least 10 data rows are required")

    task_id = uuid4()
    config = request.model_dump()
    store.put_task(task_id, {
        "task_id": task_id, "dataset_id": request.dataset_id,
        "owner_id": owner_id, "status": "pending", "current_epoch": 0,
        "total_epochs": request.epochs, "error": None,
    })
    task_record = {
        "task_id": task_id, "dataset_id": request.dataset_id,
        "owner_id": owner_id, "status": "pending", "current_epoch": 0,
        "total_epochs": request.epochs,
    }
    await infra.register_task(task_record)
    if infra.enabled:
        # In production the API only enqueues work; the independent worker trains.
        try:
            await infra.enqueue_training({
                "task_id": str(task_id),
                "dataset_id": str(request.dataset_id),
                "owner_id": owner_id,
                "config": config,
            })
        except Exception as exc:
            await infra.update_task(task_id, {
                "status": "failed", "error": f"Could not enqueue training job: {exc}"
            })
            raise HTTPException(
                status_code=503, detail="Training queue is unavailable"
            ) from exc
    else:
        # Local development fallback keeps the project usable without Docker/NATS.
        background_tasks.add_task(run_training, task_id, dataset, config)
    return TrainingAcceptedResponse(
        task_id=task_id, dataset_id=request.dataset_id, status="pending"
    )


@router.post("/tasks/{task_id}/cancel")
async def cancel_task(
    task_id: UUID,
    principal: Principal = Depends(get_current_principal),
):
    owner_id = principal.subject
    if infra.enabled:
        status = await infra.request_cancel(task_id, owner_id)
    else:
        status = store.request_cancel(task_id, owner_id)
    if status is None:
        raise HTTPException(status_code=404, detail="Task not found")
    if status in {"completed", "failed", "cancelled"}:
        return {"task_id": str(task_id), "status": status}
    return {"task_id": str(task_id), "status": "cancellation_requested"}


@router.get("/tasks/{task_id}", response_model=TaskStatusResponse)
async def get_task_status(
    task_id: UUID,
    principal: Principal = Depends(get_current_principal),
):
    task = await _get_task(task_id, principal.subject)
    if task is None:
        raise HTTPException(status_code=404, detail="Task not found")
    return TaskStatusResponse(
        task_id=task_id, dataset_id=task["dataset_id"], status=task["status"],
        current_epoch=task.get("current_epoch", 0),
        total_epochs=task.get("total_epochs", 0), error=task.get("error"),
    )


@router.get("/tasks/{task_id}/results", response_model=TrainingResultsResponse)
async def get_task_results(
    task_id: UUID,
    principal: Principal = Depends(get_current_principal),
):
    task = await _get_task(task_id, principal.subject)
    if task is None:
        raise HTTPException(status_code=404, detail="Task not found")
    if task["status"] != "completed":
        raise HTTPException(status_code=409, detail=f"Task is {task['status']}")
    result = task["result"]
    return TrainingResultsResponse(
        task_id=task_id,
        status=task["status"],
        sugeno_order=result.get("sugeno_order", 0),
        best_epoch=result["best_epoch"],
        rules_count=result["rules_count"],
        split=result["split"],
        metrics=result["metrics"],
        feature_columns=result["feature_columns"],
        target_columns=result["target_columns"],
        history=result.get("history", {}),
        test_predictions=result.get("test_predictions", {}),
    )


@router.get("/tasks/{task_id}/model")
async def download_trained_model(
    task_id: UUID,
    principal: Principal = Depends(get_current_principal),
):
    task = await _get_task(task_id, principal.subject)
    if task is None:
        raise HTTPException(status_code=404, detail="Task not found")
    if task["status"] != "completed":
        raise HTTPException(status_code=409, detail="Model is not ready")
    model_path = Path(task["result"]["model_path"])
    if not model_path.is_file():
        restored = await infra.download_model_artifact(
            task_id, model_path.name, model_path
        )
        if not restored:
            raise HTTPException(status_code=404, detail="Model artifact not found")
    return FileResponse(
        model_path, media_type="application/octet-stream",
        filename=f"anfis_{task_id}.npz",
    )


@router.get("/tasks/{task_id}/rules")
async def get_trained_rules(
    task_id: UUID,
    principal: Principal = Depends(get_current_principal),
):
    task = await _get_task(task_id, principal.subject)
    if task is None:
        raise HTTPException(status_code=404, detail="Task not found")
    if task["status"] != "completed":
        raise HTTPException(status_code=409, detail="Task is not completed")
    result = task["result"]
    return {
        "task_id": str(task_id),
        "sugeno_order": result.get("sugeno_order", 0),
        "feature_columns": result.get("feature_columns", []),
        "target_columns": result.get("target_columns", []),
        "scaler": result.get("scaler"),
        "rules": result["rules"],
    }


@router.post("/tasks/{task_id}/predict")
async def predict_with_trained_model(
    task_id: UUID,
    request: AnfisPredictRequest,
    principal: Principal = Depends(get_current_principal),
):
    """Apply a trained ANFIS model to new raw (unscaled) feature rows.

    The saved StandardScaler parameters are applied automatically, so the
    caller sends values in the original dataset units. Model and scaler
    artifacts are restored from MinIO when they are no longer on local disk.
    """
    task = await _get_task(task_id, principal.subject)
    if task is None:
        raise HTTPException(status_code=404, detail="Task not found")
    if task["status"] != "completed":
        raise HTTPException(status_code=409, detail="Model is not ready")
    result = task["result"]
    feature_columns = result["feature_columns"]
    for row in request.rows:
        if len(row) != len(feature_columns):
            raise HTTPException(
                status_code=422,
                detail=f"Each row must contain exactly {len(feature_columns)} values "
                       f"(features: {feature_columns})",
            )
    model_path = Path(result["model_path"])
    if not model_path.is_file():
        restored = await infra.download_model_artifact(task_id, model_path.name, model_path)
        if not restored:
            raise HTTPException(status_code=404, detail="Model artifact not found")
    scaler_path = Path(result["scaler_path"])
    if not scaler_path.is_file():
        restored = await infra.download_model_artifact(task_id, scaler_path.name, scaler_path)
        if not restored:
            raise HTTPException(status_code=404, detail="Scaler artifact not found")

    def _infer() -> list:
        network = FuzzyNeuralNetwork.load(str(model_path))
        with np.load(scaler_path) as scaler_data:
            mean = scaler_data["mean"]
            scale = scaler_data["scale"]
        features = (np.asarray(request.rows, dtype=float) - mean) / scale
        predictions = network.forward(features)
        if predictions.ndim == 1 or predictions.shape[-1] == 1:
            return [float(value) for value in np.asarray(predictions).ravel()]
        return [[float(value) for value in row] for row in predictions]

    predictions = await asyncio.to_thread(_infer)
    return {
        "task_id": str(task_id),
        "feature_columns": feature_columns,
        "target_columns": result["target_columns"],
        "predictions": predictions,
    }
