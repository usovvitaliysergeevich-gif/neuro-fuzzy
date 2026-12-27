import json
from contextlib import asynccontextmanager
from pathlib import Path
from uuid import uuid4

import pytest

from app.neuro_fuzzy_service.api.infrastructure import Infrastructure


class FakeConnection:
    def __init__(self, dataset=None, task=None):
        self.dataset = dataset
        self.task = task

    async def fetchrow(self, query, *args):
        return self.dataset if "FROM nf_datasets" in query else self.task


class FakePool:
    def __init__(self, conn):
        self.conn = conn

    @asynccontextmanager
    async def acquire(self):
        yield self.conn


class FakeStore:
    def __init__(self, root):
        self.datasets_dir = Path(root) / "datasets"
        self.datasets_dir.mkdir()
        import threading
        self.lock = threading.RLock()
        self.datasets = {}


@pytest.mark.asyncio
async def test_get_task_restores_durable_payload(monkeypatch):
    task_id, dataset_id = uuid4(), uuid4()
    adapter = Infrastructure()
    adapter.enabled = True
    adapter.pool = FakePool(FakeConnection(task={
        "id": task_id, "dataset_id": dataset_id, "owner_id": "u1",
        "status": "completed", "current_epoch": 20, "total_epochs": 20,
        "payload": json.dumps({"result": {"best_epoch": 18}, "error": None}),
    }))
    result = await adapter.get_task(task_id, "u1")
    assert result["status"] == "completed"
    assert result["result"]["best_epoch"] == 18
    assert result["dataset_id"] == dataset_id


@pytest.mark.asyncio
async def test_get_dataset_reads_postgres_and_caches_local_copy(tmp_path):
    dataset_id = uuid4()
    adapter = Infrastructure()
    adapter.enabled = True
    adapter.pool = FakePool(FakeConnection(dataset={
        "id": dataset_id, "owner_id": "u1", "filename": "data.csv",
        "object_name": f"u1/{dataset_id}.csv", "rows_count": 12,
        "size_bytes": 100, "columns_json": json.dumps(["x", "y"]),
    }))
    store = FakeStore(tmp_path)
    expected_path = store.datasets_dir / f"{dataset_id}.csv"
    expected_path.write_text("x,y\\n1,2\\n", encoding="utf-8")
    result = await adapter.get_dataset(dataset_id, "u1", store)
    assert result["path"] == expected_path
    assert result["columns"] == ["x", "y"]
    assert store.datasets[dataset_id]["owner_id"] == "u1"


@pytest.mark.asyncio
async def test_get_dataset_does_not_return_other_owner(tmp_path):
    dataset_id = uuid4()
    adapter = Infrastructure()
    adapter.enabled = True
    adapter.pool = FakePool(FakeConnection(dataset=None))
    result = await adapter.get_dataset(dataset_id, "wrong-user", FakeStore(tmp_path))
    assert result is None


class FakeMinio:
    def fget_object(self, bucket, object_name, destination):
        Path(destination).write_text("x,y\\n3,4\\n", encoding="utf-8")


@pytest.mark.asyncio
async def test_get_dataset_restores_missing_csv_from_minio(tmp_path):
    dataset_id = uuid4()
    adapter = Infrastructure()
    adapter.enabled = True
    adapter.bucket_datasets = "datasets"
    adapter.minio = FakeMinio()
    adapter.pool = FakePool(FakeConnection(dataset={
        "id": dataset_id, "owner_id": "u1", "filename": "remote.csv",
        "object_name": f"u1/{dataset_id}.csv", "rows_count": 1,
        "size_bytes": 8, "columns_json": ["x", "y"],
    }))
    store = FakeStore(tmp_path)
    result = await adapter.get_dataset(dataset_id, "u1", store)
    assert result["path"].is_file()
    assert result["path"].read_text(encoding="utf-8").startswith("x,y")
