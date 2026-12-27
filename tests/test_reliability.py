from __future__ import annotations

import asyncio
from uuid import uuid4

import pytest

from app.neuro_fuzzy_service.api.storage import LocalArtifactStore
from app.neuro_fuzzy_service.api.service import TrainingCancelled, _train_sync
from app.neuro_fuzzy_service import worker


def test_local_store_cancel_pending_task():
    store = LocalArtifactStore()
    task_id = uuid4()
    store.put_task(task_id, {"owner_id": "alice", "status": "pending"})
    assert store.request_cancel(task_id, "alice") == "cancelled"
    assert store.get_task(task_id, "alice")["status"] == "cancelled"


def test_local_store_cancel_running_task_sets_event():
    store = LocalArtifactStore()
    task_id = uuid4()
    store.put_task(task_id, {"owner_id": "alice", "status": "training"})
    assert store.request_cancel(task_id, "alice") == "cancellation_requested"
    assert store.is_cancel_requested(task_id) is True


def test_local_store_cannot_cancel_other_users_task():
    store = LocalArtifactStore()
    task_id = uuid4()
    store.put_task(task_id, {"owner_id": "alice", "status": "pending"})
    assert store.request_cancel(task_id, "bob") is None


def test_training_cancel_check_stops_before_next_epoch(tmp_path):
    import numpy as np
    # Cancellation is checked before any epoch update, so no model artifact is written.
    dataset = {"path": tmp_path / "unused.csv", "dataset_id": uuid4()}
    config = {
        "feature_columns": ["x"], "target_columns": ["y"],
        "train_fraction": 0.7, "validation_fraction": 0.15,
        "test_fraction": 0.15, "random_state": 1, "epochs": 2,
        "learning_rate": 0.03, "nodes_per_input": 2,
    }
    # The synchronous trainer checks cancellation before loading the data loop.
    # Provide a minimal valid CSV so the workflow reaches the epoch boundary.
    dataset["path"].write_text("x,y\n" + "".join(f"{i},{i*i}\n" for i in range(30)))
    with pytest.raises(TrainingCancelled):
        _train_sync(uuid4(), dataset, config, tmp_path / "models",
                    cancel_check=lambda: True)


def test_worker_retry_uses_bounded_exponential_delay(monkeypatch):
    class Metadata:
        num_delivered = 3

    class BrokenMessage:
        data = b'{"task_id":"00000000-0000-0000-0000-000000000001"}'
        metadata = Metadata()
        nak_delay = None
        acked = False
        async def ack(self): self.acked = True
        async def nak(self, delay=None): self.nak_delay = delay

    async def failing_process(_message):
        raise RuntimeError("temporary storage outage")

    monkeypatch.setattr(worker, "process_message", failing_process)
    monkeypatch.setenv("WORKER_MAX_ATTEMPTS", "5")
    message = BrokenMessage()
    asyncio.run(worker._handle_with_retry(message))
    assert message.nak_delay == 20
    assert not message.acked


def test_cancel_endpoint_marks_pending_task_cancelled(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from app.neuro_fuzzy_service.api.app import app
    from app.neuro_fuzzy_service.api.storage import store

    store.root = tmp_path
    store.datasets_dir = tmp_path / "datasets"
    store.models_dir = tmp_path / "models"
    store.datasets_dir.mkdir(exist_ok=True)
    store.models_dir.mkdir(exist_ok=True)
    task_id = uuid4()
    store.put_task(task_id, {
        "owner_id": "alice", "dataset_id": uuid4(), "status": "pending",
        "current_epoch": 0, "total_epochs": 10,
    })
    with TestClient(app) as client:
        response = client.post(
            f"/api/v1/tasks/{task_id}/cancel",
            headers={"X-User-ID": "alice"},
        )
    assert response.status_code == 200
    assert response.json()["status"] == "cancelled"
    assert store.get_task(task_id, "alice")["status"] == "cancelled"
