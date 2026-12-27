import pytest

from app.neuro_fuzzy_service.api.infrastructure import Infrastructure


def test_infrastructure_disabled_by_default(monkeypatch):
    monkeypatch.delenv("INFRA_ENABLED", raising=False)
    adapter = Infrastructure()
    assert adapter.enabled is False
    assert adapter.health() == {
        "enabled": False, "postgres": False, "minio": False,
        "redis": False, "nats": False, "jetstream": False,
    }


@pytest.mark.asyncio
async def test_disabled_adapters_are_safe_noops(monkeypatch, tmp_path):
    monkeypatch.setenv("INFRA_ENABLED", "false")
    adapter = Infrastructure()
    await adapter.connect()
    await adapter.save_dataset_metadata({"dataset_id": "id"})
    await adapter.register_task({"task_id": "task"})
    await adapter.update_task("task", {"status": "completed"})
    await adapter.publish("subject", {"status": "ok"})
    await adapter.save_model_artifacts("task", {})
    await adapter.close()
    assert adapter.health()["enabled"] is False
