"""Dataset and artifact storage adapter.

Local filesystem is the development/test backend. Dataset contents are normalized
to UTF-8 CSV; exports can be generated as CSV or XLSX on demand.
"""
from __future__ import annotations

import asyncio
import io
import os
import threading
from pathlib import Path
from uuid import UUID, uuid4

import pandas as pd
from fastapi import UploadFile


MAX_DATASET_BYTES = 50 * 1024 * 1024
ALLOWED_SUFFIXES = {".csv", ".xlsx"}


class LocalArtifactStore:
    def __init__(self, root: str | Path | None = None):
        self.root = Path(root or os.getenv("NEURO_FUZZY_DATA_DIR", ".data/neuro_fuzzy"))
        self.datasets_dir = self.root / "datasets"
        self.models_dir = self.root / "models"
        self.datasets_dir.mkdir(parents=True, exist_ok=True)
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.datasets: dict[UUID, dict] = {}
        self.tasks: dict[UUID, dict] = {}
        self.cancel_events: dict[UUID, threading.Event] = {}
        self.lock = threading.RLock()

    @staticmethod
    def _parse_dataset(content: bytes, filename: str) -> tuple[pd.DataFrame, list[str]]:
        suffix = Path(filename).suffix.lower()
        if suffix not in ALLOWED_SUFFIXES:
            raise ValueError("Only .csv and .xlsx files are supported")
        if not content:
            raise ValueError("Uploaded dataset is empty")
        if len(content) > MAX_DATASET_BYTES:
            raise ValueError("Dataset exceeds the 50 MB limit")
        try:
            if suffix == ".csv":
                frame = pd.read_csv(io.BytesIO(content), encoding="utf-8-sig")
            else:
                frame = pd.read_excel(io.BytesIO(content), engine="openpyxl")
        except Exception as exc:
            raise ValueError("File is not a valid UTF-8 CSV or XLSX dataset") from exc
        if frame.empty:
            raise ValueError("Dataset must contain at least one data row")
        columns = [str(column).strip() for column in frame.columns]
        if not columns or any(not name for name in columns):
            raise ValueError("Dataset contains an empty column name")
        if len(set(columns)) != len(columns):
            raise ValueError("Dataset contains duplicate column names")
        frame.columns = columns
        return frame, columns

    async def save_dataset(self, upload: UploadFile, owner_id: str) -> dict:
        filename = Path(upload.filename or "dataset.csv").name
        content = await upload.read(MAX_DATASET_BYTES + 1)
        return self.save_dataset_bytes(content, filename, owner_id)

    def save_dataset_bytes(self, content: bytes, filename: str, owner_id: str) -> dict:
        filename = Path(filename).name
        frame, columns = self._parse_dataset(content, filename)
        dataset_id = uuid4()
        path = self.datasets_dir / f"{dataset_id}.csv"
        frame.to_csv(path, index=False, encoding="utf-8")
        record = {
            "dataset_id": dataset_id, "filename": filename, "path": path,
            "owner_id": owner_id, "columns": columns, "rows": int(len(frame)),
            "size_bytes": len(content), "source_format": Path(filename).suffix.lower(),
        }
        with self.lock:
            self.datasets[dataset_id] = record
        return dict(record)

    def get_dataset(self, dataset_id: UUID, owner_id: str) -> dict | None:
        with self.lock:
            item = self.datasets.get(dataset_id)
            if not item or item["owner_id"] != owner_id:
                return None
            return dict(item)

    def read_dataset_frame(self, dataset_id: UUID, owner_id: str) -> pd.DataFrame | None:
        item = self.get_dataset(dataset_id, owner_id)
        if item is None:
            return None
        return pd.read_csv(item["path"])

    def replace_dataset_frame(self, dataset_id: UUID, owner_id: str, frame: pd.DataFrame) -> dict | None:
        item = self.get_dataset(dataset_id, owner_id)
        if item is None:
            return None
        if frame.empty:
            raise ValueError("Dataset must contain at least one row")
        if len(frame.columns) == 0 or len(set(map(str, frame.columns))) != len(frame.columns):
            raise ValueError("Dataset must contain unique named columns")
        path = Path(item["path"])
        temporary = path.with_suffix(".tmp")
        frame.to_csv(temporary, index=False, encoding="utf-8")
        temporary.replace(path)
        item.update({"columns": list(map(str, frame.columns)), "rows": int(len(frame)),
                     "size_bytes": path.stat().st_size})
        with self.lock:
            self.datasets[dataset_id] = item
        return dict(item)

    def preview_dataset(self, dataset_id: UUID, owner_id: str, limit: int = 100) -> list[dict] | None:
        item = self.get_dataset(dataset_id, owner_id)
        if item is None:
            return None
        frame = pd.read_csv(item["path"]).head(limit)
        frame = frame.astype(object).where(pd.notna(frame), None)
        return frame.to_dict(orient="records")

    def list_datasets(self, owner_id: str) -> list[dict]:
        with self.lock:
            items = [dict(item) for item in self.datasets.values() if item["owner_id"] == owner_id]
        return sorted(items, key=lambda item: str(item["dataset_id"]))

    def rename_dataset(self, dataset_id: UUID, owner_id: str, filename: str) -> dict | None:
        safe_name = Path(filename).name.strip()
        if not safe_name or Path(safe_name).suffix.lower() not in ALLOWED_SUFFIXES:
            raise ValueError("Filename must end with .csv or .xlsx")
        with self.lock:
            item = self.datasets.get(dataset_id)
            if not item or item["owner_id"] != owner_id:
                return None
            item["filename"] = safe_name
            return dict(item)

    def delete_dataset(self, dataset_id: UUID, owner_id: str) -> bool:
        with self.lock:
            item = self.datasets.get(dataset_id)
            if not item or item["owner_id"] != owner_id:
                return False
            self.datasets.pop(dataset_id)
        Path(item["path"]).unlink(missing_ok=True)
        return True

    def export_dataset(self, dataset_id: UUID, owner_id: str, fmt: str) -> tuple[bytes, str, str] | None:
        item = self.get_dataset(dataset_id, owner_id)
        if item is None:
            return None
        fmt = fmt.lower()
        if fmt not in {"csv", "xlsx"}:
            raise ValueError("Format must be csv or xlsx")
        frame = pd.read_csv(item["path"])
        stem = Path(item["filename"]).stem or "dataset"
        if fmt == "csv":
            data = frame.to_csv(index=False).encode("utf-8-sig")
            return data, f"{stem}.csv", "text/csv; charset=utf-8"
        buffer = io.BytesIO()
        frame.to_excel(buffer, index=False, engine="openpyxl")
        return buffer.getvalue(), f"{stem}.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"

    def get_task(self, task_id: UUID, owner_id: str) -> dict | None:
        with self.lock:
            item = self.tasks.get(task_id)
            if not item or item.get("owner_id") != owner_id:
                return None
            return dict(item)

    def put_task(self, task_id: UUID, data: dict) -> None:
        with self.lock:
            current = self.tasks.setdefault(task_id, {})
            current.update(data)

    def request_cancel(self, task_id: UUID, owner_id: str) -> str | None:
        with self.lock:
            task = self.tasks.get(task_id)
            if not task or task.get("owner_id") != owner_id:
                return None
            status = task.get("status")
            if status in {"completed", "failed", "cancelled"}:
                return status
            if status == "pending":
                task["status"] = "cancelled"
                task["error"] = "Cancelled by user"
                return "cancelled"
            self.cancel_events.setdefault(task_id, threading.Event()).set()
            return "cancellation_requested"

    def is_cancel_requested(self, task_id: UUID) -> bool:
        with self.lock:
            event = self.cancel_events.get(task_id)
            return bool(event and event.is_set())


store = LocalArtifactStore()
