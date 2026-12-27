from __future__ import annotations

import json
import asyncio
from uuid import uuid4

import pytest

from app.neuro_fuzzy_service import worker


class FakeMessage:
    def __init__(self, payload):
        self.data = json.dumps(payload).encode()
        self.acked = False
        self.naked = False
        self.nak_delay = None

    async def ack(self):
        self.acked = True

    async def nak(self, delay=None):
        self.naked = True
        self.nak_delay = delay


def test_worker_processes_and_acknowledges_job(monkeypatch, tmp_path):
    task_id, dataset_id = uuid4(), uuid4()
    job = {
        "task_id": str(task_id), "dataset_id": str(dataset_id),
        "owner_id": "test-user", "config": {"epochs": 3},
    }
    dataset = {"dataset_id": dataset_id, "path": tmp_path / "data.csv"}
    calls = {"claimed": 0, "trained": 0}

    async def get_task(*args):
        return {"status": "pending"}

    async def claim_task(*args):
        calls["claimed"] += 1
        return True

    async def update_task(*args):
        return None

    async def get_dataset(*args):
        return dataset

    async def fake_train(*args, **kwargs):
        calls["trained"] += 1

    async def clear_cancel(*args): return None
    async def cancel_check(*args): return False
    monkeypatch.setattr(worker.infra, "clear_cancel_request", clear_cancel)
    monkeypatch.setattr(worker.infra, "is_cancel_requested", cancel_check)
    monkeypatch.setattr(worker.infra, "get_task", get_task)
    monkeypatch.setattr(worker.infra, "claim_task", claim_task)
    monkeypatch.setattr(worker.infra, "update_task", update_task)
    monkeypatch.setattr(worker.infra, "get_dataset", get_dataset)
    monkeypatch.setattr(worker, "run_training", fake_train)

    message = FakeMessage(job)
    asyncio.run(worker.process_message(message))

    assert message.acked
    assert calls == {"claimed": 1, "trained": 1}


def test_worker_skips_already_completed_task(monkeypatch):
    task_id, dataset_id = uuid4(), uuid4()
    async def get_task(*args):
        return {"status": "completed"}
    async def should_not_claim(*args):
        raise AssertionError("completed task must not be claimed")

    monkeypatch.setattr(worker.infra, "get_task", get_task)
    monkeypatch.setattr(worker.infra, "claim_task", should_not_claim)
    message = FakeMessage({
        "task_id": str(task_id), "dataset_id": str(dataset_id),
        "owner_id": "test-user", "config": {"epochs": 1},
    })
    asyncio.run(worker.process_message(message))
    assert message.acked


def test_worker_marks_missing_dataset_failed(monkeypatch):
    task_id, dataset_id = uuid4(), uuid4()
    updates = []
    async def get_task(*args):
        return {"status": "pending"}
    async def claim_task(*args):
        return True
    async def update_task(*args):
        updates.append(args[1])
    async def get_dataset(*args):
        return None
    async def publish(*args):
        return None

    monkeypatch.setattr(worker.infra, "get_task", get_task)
    monkeypatch.setattr(worker.infra, "claim_task", claim_task)
    monkeypatch.setattr(worker.infra, "update_task", update_task)
    monkeypatch.setattr(worker.infra, "get_dataset", get_dataset)
    monkeypatch.setattr(worker.infra, "publish", publish)

    message = FakeMessage({
        "task_id": str(task_id), "dataset_id": str(dataset_id),
        "owner_id": "test-user", "config": {"epochs": 1},
    })
    asyncio.run(worker.process_message(message))
    assert message.acked
    assert updates[-1]["status"] == "failed"


def test_worker_acknowledges_malformed_message():
    message = FakeMessage({"task_id": "not-a-uuid"})
    asyncio.run(worker.process_message(message))
    assert message.acked


def test_api_enqueues_instead_of_training_when_infrastructure_enabled(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from app.neuro_fuzzy_service.api.app import app
    from app.neuro_fuzzy_service.api.storage import store
    from app.neuro_fuzzy_service.api.infrastructure import infra
    import io

    store.root = tmp_path
    store.datasets_dir = tmp_path / "datasets"
    store.models_dir = tmp_path / "models"
    store.datasets_dir.mkdir()
    store.models_dir.mkdir()
    store.datasets.clear()
    store.tasks.clear()

    queued = []
    async def get_dataset(dataset_id_arg, owner_id, local_store):
        # Fake the durable repository by returning the uploaded record.
        from uuid import UUID
        return local_store.get_dataset(UUID(str(dataset_id_arg)), owner_id)
    async def register_task(*args):
        return None
    async def enqueue(payload):
        queued.append(payload)

    with TestClient(app) as client:
        rows = ["x,y"]
        for i in range(30):
            x = i / 10
            rows.append(f"{x},{x * x}")
        uploaded = client.post(
            "/api/v1/datasets/upload",
            files={"file": ("queued.csv", io.BytesIO("\n".join(rows).encode()), "text/csv")},
        )
        assert uploaded.status_code == 201
        dataset_id = uploaded.json()["dataset_id"]

        monkeypatch.setattr(infra, "enabled", True)
        monkeypatch.setattr(infra, "get_dataset", get_dataset)
        monkeypatch.setattr(infra, "register_task", register_task)
        monkeypatch.setattr(infra, "enqueue_training", enqueue)

        response = client.post(
            "/api/v1/networks/train",
            json={
                "dataset_id": dataset_id,
                "feature_columns": ["x"],
                "target_columns": ["y"],
                "epochs": 5,
            },
        )
        assert response.status_code == 202
        assert len(queued) == 1
        assert queued[0]["dataset_id"] == dataset_id
        assert queued[0]["config"]["epochs"] == 5
        task_id = response.json()["task_id"]
        assert store.get_task(__import__("uuid").UUID(task_id), "local-user")["status"] == "pending"
        monkeypatch.setattr(infra, "enabled", False)

    store.datasets.clear()
    store.tasks.clear()


def test_worker_delays_redelivery_while_task_is_claimed(monkeypatch):
    task_id, dataset_id = uuid4(), uuid4()
    async def get_task(*args):
        return {"status": "training"}
    async def claim_task(*args):
        return False

    monkeypatch.setattr(worker.infra, "get_task", get_task)
    monkeypatch.setattr(worker.infra, "claim_task", claim_task)
    message = FakeMessage({
        "task_id": str(task_id), "dataset_id": str(dataset_id),
        "owner_id": "test-user", "config": {"epochs": 1},
    })
    asyncio.run(worker.process_message(message))
    assert message.naked
    assert message.nak_delay == 60
    assert not message.acked
