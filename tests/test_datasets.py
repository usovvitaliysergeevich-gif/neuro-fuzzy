from __future__ import annotations

import io
from uuid import UUID

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from app.neuro_fuzzy_service.api.app import app
from app.neuro_fuzzy_service.api.storage import store


@pytest.fixture()
def client(tmp_path, monkeypatch):
    store.root = tmp_path
    store.datasets_dir = tmp_path / "datasets"
    store.models_dir = tmp_path / "models"
    store.datasets_dir.mkdir(parents=True)
    store.models_dir.mkdir(parents=True)
    store.datasets.clear()
    store.tasks.clear()
    with TestClient(app, headers={"X-User-ID": "alice"}) as test_client:
        yield test_client
    store.datasets.clear()
    store.tasks.clear()


def csv_upload(client, user="alice"):
    return client.post(
        "/api/v1/datasets/upload",
        headers={"X-User-ID": user},
        files={"file": ("sample.csv", b"x,y\n1,2\n3,4\n", "text/csv")},
    )


def test_upload_csv_and_get_one(client):
    response = csv_upload(client)
    assert response.status_code == 201
    body = response.json()
    assert body["rows"] == 2
    got = client.get(f"/api/v1/datasets/{body['dataset_id']}")
    assert got.status_code == 200
    assert got.json()["columns"] == ["x", "y"]
    assert got.json()["preview"][0] == {"x": 1, "y": 2}


def test_upload_xlsx(client):
    buffer = io.BytesIO()
    pd.DataFrame({"depth": [1, 2], "value": [3.5, 4.5]}).to_excel(buffer, index=False)
    response = client.post(
        "/api/v1/datasets/upload",
        files={"file": ("table.xlsx", buffer.getvalue(),
                        "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")},
    )
    assert response.status_code == 201
    assert response.json()["columns"] == ["depth", "value"]


def test_list_is_scoped_to_user(client):
    one = csv_upload(client, "alice").json()
    two = csv_upload(client, "bob").json()
    listed = client.get("/api/v1/datasets", headers={"X-User-ID": "alice"})
    assert [item["dataset_id"] for item in listed.json()] == [one["dataset_id"]]
    assert two["dataset_id"] not in [item["dataset_id"] for item in listed.json()]


def test_external_url_upload_route(client, monkeypatch):
    from app.neuro_fuzzy_service.api import router
    monkeypatch.setattr(router, "_fetch_external_dataset",
                        lambda url: (b"a,b\n5,6\n", "remote.csv"))
    response = client.post("/api/v1/datasets/from-url",
                           json={"url": "https://example.org/data.csv"})
    assert response.status_code == 201
    assert response.json()["filename"] == "remote.csv"


def test_external_url_rejects_private_host():
    from app.neuro_fuzzy_service.api.router import _fetch_external_dataset
    with pytest.raises(ValueError, match="private or local"):
        _fetch_external_dataset("http://127.0.0.1/data.csv")


def test_rename_dataset(client):
    created = csv_upload(client).json()
    renamed = client.patch(f"/api/v1/datasets/{created['dataset_id']}",
                           json={"filename": "renamed.csv"})
    assert renamed.status_code == 200
    assert renamed.json()["filename"] == "renamed.csv"


def test_delete_dataset_and_not_found(client):
    created = csv_upload(client).json()
    dataset_id = created["dataset_id"]
    assert client.delete(f"/api/v1/datasets/{dataset_id}").status_code == 204
    assert client.get(f"/api/v1/datasets/{dataset_id}").status_code == 404


def test_download_csv_and_xlsx(client):
    created = csv_upload(client).json()
    dataset_id = created["dataset_id"]
    csv_response = client.get(f"/api/v1/datasets/{dataset_id}/download?format=csv")
    xlsx_response = client.get(f"/api/v1/datasets/{dataset_id}/download?format=xlsx")
    assert csv_response.status_code == 200
    assert csv_response.headers["content-type"].startswith("text/csv")
    assert b"x,y" in csv_response.content
    assert xlsx_response.status_code == 200
    assert xlsx_response.content[:2] == b"PK"


def test_owner_cannot_read_rename_delete_or_download_another_users_dataset(client):
    created = csv_upload(client, "alice").json()
    dataset_id = created["dataset_id"]
    headers = {"X-User-ID": "bob"}
    assert client.get(f"/api/v1/datasets/{dataset_id}", headers=headers).status_code == 404
    assert client.patch(f"/api/v1/datasets/{dataset_id}", headers=headers,
                        json={"filename": "stolen.csv"}).status_code == 404
    assert client.delete(f"/api/v1/datasets/{dataset_id}", headers=headers).status_code == 404
    assert client.get(f"/api/v1/datasets/{dataset_id}/download", headers=headers).status_code == 404
    assert store.get_dataset(UUID(dataset_id), "alice") is not None


def test_invalid_extension_and_export_format(client):
    bad = client.post("/api/v1/datasets/upload",
                      files={"file": ("bad.txt", b"no", "text/plain")})
    assert bad.status_code == 400
    created = csv_upload(client).json()
    bad_export = client.get(f"/api/v1/datasets/{created['dataset_id']}/download?format=pdf")
    assert bad_export.status_code == 400


def test_rename_rejects_invalid_extension(client):
    created = csv_upload(client).json()
    response = client.patch(f"/api/v1/datasets/{created['dataset_id']}",
                            json={"filename": "renamed.exe"})
    assert response.status_code == 400


@pytest.mark.asyncio
async def test_minio_postgres_adapter_dataset_lifecycle(tmp_path, monkeypatch):
    from contextlib import asynccontextmanager
    from types import SimpleNamespace
    from app.neuro_fuzzy_service.api.infrastructure import Infrastructure
    from app.neuro_fuzzy_service.api.storage import LocalArtifactStore

    class FakeConnection:
        def __init__(self):
            self.executed = []
        async def execute(self, query, *args):
            self.executed.append((query, args))
            return "UPDATE 1"
        async def fetchrow(self, query, *args):
            if "SELECT object_name" in query:
                return {"object_name": "alice/sample.csv"}
            return {
                "id": dataset_id, "owner_id": "alice", "filename": "sample.csv",
                "object_name": "alice/sample.csv", "rows_count": 1,
                "size_bytes": 8, "columns_json": ["a", "b"],
            }
        async def fetch(self, query, *args):
            return [{
                "id": dataset_id, "owner_id": "alice", "filename": "sample.csv",
                "object_name": "alice/sample.csv", "rows_count": 1,
                "size_bytes": 8, "columns_json": ["a", "b"],
            }]

    class FakePool:
        def __init__(self):
            self.conn = FakeConnection()
        @asynccontextmanager
        async def acquire(self):
            yield self.conn

    class FakeMinio:
        def __init__(self):
            self.uploaded = []
            self.removed = []
        def fput_object(self, bucket, name, path):
            self.uploaded.append((bucket, name, path))
        def fget_object(self, bucket, name, path):
            from pathlib import Path
            Path(path).write_bytes(b"a,b\n1,2\n")
        def remove_object(self, bucket, name):
            self.removed.append((bucket, name))

    adapter = Infrastructure()
    adapter.enabled = True
    adapter.pool = FakePool()
    adapter.minio = FakeMinio()
    adapter.bucket_datasets = "datasets"
    local = LocalArtifactStore(tmp_path)
    local.datasets_dir.mkdir(parents=True, exist_ok=True)
    record = local.save_dataset_bytes(b"a,b\n1,2\n", "sample.csv", "alice")
    dataset_id = record["dataset_id"]

    await adapter.save_dataset_metadata(record)
    assert adapter.minio.uploaded[0][1] == f"alice/{dataset_id}.csv"
    assert "INSERT INTO nf_datasets" in adapter.pool.conn.executed[0][0]

    listed = await adapter.list_datasets("alice", local)
    assert len(listed) == 1
    assert listed[0]["dataset_id"] == dataset_id
    assert listed[0]["path"].is_file()

    assert await adapter.rename_dataset_metadata(dataset_id, "alice", "renamed.csv")
    assert await adapter.delete_dataset(dataset_id, "alice", local)
    assert adapter.minio.removed == [("datasets", "alice/sample.csv")]


def test_persistent_mode_does_not_fall_back_to_stale_local_dataset(client, monkeypatch):
    from app.neuro_fuzzy_service.api import router
    created = csv_upload(client).json()
    dataset_id = UUID(created["dataset_id"])
    monkeypatch.setattr(router.infra, "enabled", True)

    async def no_durable_record(dataset_id_arg, owner_id, local_store):
        return None

    monkeypatch.setattr(router.infra, "get_dataset", no_durable_record)
    response = client.get(f"/api/v1/datasets/{dataset_id}")
    assert response.status_code == 404


def test_persistent_mode_uses_repository_for_rename_and_delete(client, monkeypatch):
    from app.neuro_fuzzy_service.api import router
    created = csv_upload(client).json()
    dataset_id = UUID(created["dataset_id"])
    monkeypatch.setattr(router.infra, "enabled", True)
    calls = []

    async def durable_rename(dataset_id_arg, owner_id, filename, local_store):
        calls.append(("rename", dataset_id_arg, owner_id, filename))
        return {"dataset_id": dataset_id_arg, "filename": filename,
                "size_bytes": 8, "columns": ["x", "y"], "rows": 1}

    async def durable_delete(dataset_id_arg, owner_id, local_store):
        calls.append(("delete", dataset_id_arg, owner_id))
        return True

    monkeypatch.setattr(router.infra, "rename_dataset", durable_rename)
    monkeypatch.setattr(router.infra, "delete_dataset", durable_delete)
    renamed = client.patch(f"/api/v1/datasets/{dataset_id}", json={"filename": "durable.csv"})
    assert renamed.status_code == 200
    deleted = client.delete(f"/api/v1/datasets/{dataset_id}")
    assert deleted.status_code == 204
    assert [call[0] for call in calls] == ["rename", "delete"]
