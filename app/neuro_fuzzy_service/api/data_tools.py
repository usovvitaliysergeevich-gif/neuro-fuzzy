"""REST API for the nine dataset-processing operations and nine analysis methods."""
from __future__ import annotations
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field
from pathlib import Path

from .auth import Principal, get_current_principal
from .storage import store
from .infrastructure import infra
from app.neuro_fuzzy_service.processing import service as processing
from app.neuro_fuzzy_service.processing import analysis

router = APIRouter(prefix="/api/v1", tags=["Data processing and classical analysis"])


class ColumnsRequest(BaseModel):
    columns: list[str] = Field(min_length=1)

class RowsRequest(BaseModel):
    row_indices: list[int] = Field(min_length=1)

class CellEditRequest(BaseModel):
    row_index: int = Field(ge=0)
    column: str = Field(min_length=1)
    value: object

class MissingRowsRequest(BaseModel):
    subset: list[str] | None = None

class FillMeanRequest(BaseModel):
    columns: list[str] | None = None

class ScaleRequest(BaseModel):
    columns: list[str] = Field(min_length=1)
    scaler: str = "standard"
    suffix: str = "_scaled"

class EncodeRequest(BaseModel):
    columns: list[str] = Field(min_length=1)
    suffix: str = "_encoded"
    drop_original: bool = True

class OneHotRequest(BaseModel):
    columns: list[str] = Field(min_length=1)
    drop_original: bool = True

class CorrelationRequest(BaseModel):
    dataset_id: UUID
    columns: list[str] | None = None

class TrainAnalysisRequest(BaseModel):
    dataset_id: UUID
    model_type: str
    feature_columns: list[str] = Field(min_length=1)
    target_column: str = Field(min_length=1)
    params: dict = Field(default_factory=dict)

class PredictRequest(BaseModel):
    model_id: UUID
    features: dict[str, float]


async def _frame(dataset_id: UUID, owner_id: str):
    record = await infra.get_dataset(dataset_id, owner_id, store) if infra.enabled else store.get_dataset(dataset_id, owner_id)
    if record is None:
        raise HTTPException(status_code=404, detail="Dataset not found")
    frame = store.read_dataset_frame(dataset_id, owner_id)
    if frame is None:
        raise HTTPException(status_code=404, detail="Dataset content not found")
    return frame


async def _persist(dataset_id: UUID, owner_id: str, frame):
    original = store.get_dataset(dataset_id, owner_id)
    if original is None:
        raise HTTPException(status_code=404, detail="Dataset not found")
    original_bytes = Path(original["path"]).read_bytes()
    try:
        record = store.replace_dataset_frame(dataset_id, owner_id, frame)
        if record is None:
            raise HTTPException(status_code=404, detail="Dataset not found")
        await infra.update_dataset_content(record)
        return {"dataset_id": str(dataset_id), "rows": record["rows"], "columns": record["columns"]}
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except HTTPException:
        raise
    except Exception as exc:
        # Restore the previous local bytes and metadata if durable synchronization fails.
        Path(original["path"]).write_bytes(original_bytes)
        with store.lock:
            store.datasets[dataset_id] = original
        try:
            await infra.update_dataset_content(original)
        except Exception:
            pass
        raise HTTPException(status_code=503, detail="Could not persist transformed dataset; original data restored locally") from exc


def _run(operation, *args, **kwargs):
    try:
        return operation(*args, **kwargs)
    except (ValueError, TypeError, KeyError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@router.post("/datasets/{dataset_id}/processing/remove-columns")
async def remove_columns(dataset_id: UUID, request: ColumnsRequest, p: Principal = Depends(get_current_principal)):
    frame = await _frame(dataset_id, p.subject)
    return await _persist(dataset_id, p.subject, _run(processing.remove_columns, frame, request.columns))

@router.post("/datasets/{dataset_id}/processing/remove-rows")
async def remove_rows(dataset_id: UUID, request: RowsRequest, p: Principal = Depends(get_current_principal)):
    frame = await _frame(dataset_id, p.subject)
    return await _persist(dataset_id, p.subject, _run(processing.remove_rows, frame, request.row_indices))

@router.patch("/datasets/{dataset_id}/processing/cell")
async def edit_cell(dataset_id: UUID, request: CellEditRequest, p: Principal = Depends(get_current_principal)):
    frame = await _frame(dataset_id, p.subject)
    return await _persist(dataset_id, p.subject, _run(processing.edit_cell, frame, request.row_index, request.column, request.value))

@router.get("/datasets/{dataset_id}/processing/missing")
async def check_missing(dataset_id: UUID, p: Principal = Depends(get_current_principal)):
    return processing.missing_report(await _frame(dataset_id, p.subject))

@router.post("/datasets/{dataset_id}/processing/drop-missing")
async def drop_missing(dataset_id: UUID, request: MissingRowsRequest, p: Principal = Depends(get_current_principal)):
    frame = await _frame(dataset_id, p.subject)
    return await _persist(dataset_id, p.subject, _run(processing.drop_missing_rows, frame, request.subset))

@router.post("/datasets/{dataset_id}/processing/fill-mean")
async def fill_mean(dataset_id: UUID, request: FillMeanRequest, p: Principal = Depends(get_current_principal)):
    frame = await _frame(dataset_id, p.subject)
    return await _persist(dataset_id, p.subject, _run(processing.fill_missing_mean, frame, request.columns))

@router.post("/datasets/{dataset_id}/processing/scale")
async def scale(dataset_id: UUID, request: ScaleRequest, p: Principal = Depends(get_current_principal)):
    frame = await _frame(dataset_id, p.subject)
    return await _persist(dataset_id, p.subject, _run(processing.scale_columns, frame, request.columns, request.scaler, request.suffix))

@router.post("/datasets/{dataset_id}/processing/encode")
async def encode(dataset_id: UUID, request: EncodeRequest, p: Principal = Depends(get_current_principal)):
    frame = await _frame(dataset_id, p.subject)
    return await _persist(dataset_id, p.subject, _run(processing.encode_categories, frame, request.columns, request.suffix, request.drop_original))

@router.post("/datasets/{dataset_id}/processing/one-hot")
async def one_hot(dataset_id: UUID, request: OneHotRequest, p: Principal = Depends(get_current_principal)):
    frame = await _frame(dataset_id, p.subject)
    return await _persist(dataset_id, p.subject, _run(processing.one_hot_encode, frame, request.columns, request.drop_original))

@router.post("/analysis/correlation")
async def get_correlation(request: CorrelationRequest, p: Principal = Depends(get_current_principal)):
    frame = await _frame(request.dataset_id, p.subject)
    return _run(analysis.correlation, frame, request.columns)

@router.post("/analysis/models")
async def build_analysis_model(request: TrainAnalysisRequest, p: Principal = Depends(get_current_principal)):
    frame = await _frame(request.dataset_id, p.subject)
    result = _run(analysis.train_model, frame, request.model_type, request.feature_columns,
                  request.target_column, request.params, store.models_dir, p.subject)
    if infra.enabled:
        try:
            await infra.save_analysis_model(result["model_id"], p.subject, result,
                                            Path(store.models_dir) / f"{result['model_id']}.joblib")
        except Exception as exc:
            # Durable synchronization failed: remove local artifacts so no orphan model remains.
            for suffix in (".joblib", ".json"):
                try:
                    (Path(store.models_dir) / f"{result['model_id']}{suffix}").unlink(missing_ok=True)
                except OSError:
                    pass
            analysis.MODEL_INDEX.pop(result["model_id"], None)
            raise HTTPException(status_code=503, detail="Could not persist trained model") from exc
    return result

@router.post("/analysis/predict")
async def predict_analysis_model(request: PredictRequest, p: Principal = Depends(get_current_principal)):
    model_id = str(request.model_id)
    try:
        return analysis.predict(model_id, p.subject, request.features, store.models_dir)
    except KeyError as exc:
        # The model may live only in MinIO/PostgreSQL (e.g. after an API restart).
        if infra.enabled:
            try:
                restored = await infra.restore_analysis_model(model_id, p.subject, Path(store.models_dir))
            except Exception as inner_exc:
                raise HTTPException(status_code=503, detail="Model storage is unavailable") from inner_exc
            if restored:
                try:
                    return analysis.predict(model_id, p.subject, request.features, store.models_dir)
                except KeyError as retry_exc:
                    raise HTTPException(status_code=404, detail=str(retry_exc)) from retry_exc
                except (ValueError, TypeError) as retry_exc:
                    raise HTTPException(status_code=422, detail=str(retry_exc)) from retry_exc
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
