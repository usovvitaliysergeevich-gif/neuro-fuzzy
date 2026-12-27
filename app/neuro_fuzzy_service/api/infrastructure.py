"""Optional infrastructure adapters for PostgreSQL, MinIO, Redis and NATS.

Enable with INFRA_ENABLED=true. Local filesystem storage remains the default for tests.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any
from uuid import UUID


def _parse_feature_list(value: Any) -> list[str]:
    """Normalize a stored feature list to Python list[str].

    asyncpg without a registered JSON codec returns JSONB columns as str,
    so ``list(row["features_json"])`` would split the JSON text into single
    characters. Accept both raw strings and already-parsed sequences.
    """
    if isinstance(value, str):
        return json.loads(value)
    return list(value)


class Infrastructure:
    def __init__(self):
        self.enabled = os.getenv("INFRA_ENABLED", "false").lower() in {"1", "true", "yes"}
        self.pool = None
        self.minio = None
        self.redis = None
        self.nats = None
        self.js = None
        self.bucket_datasets = os.getenv("MINIO_BUCKET_DATASETS", "datasets")
        self.bucket_models = os.getenv("MINIO_BUCKET_MODELS", "trained-models")

    async def connect(self) -> None:
        if not self.enabled:
            return
        import asyncpg
        import redis.asyncio as redis
        from minio import Minio
        from nats.aio.client import Client as NATS

        db_url = os.environ["DB_URL"]
        self.pool = await asyncpg.create_pool(db_url, min_size=1, max_size=5)
        # Database schema is managed by Alembic before API/Worker startup.
        # Fail fast with a clear error if migrations were not applied.
        async with self.pool.acquire() as conn:
            await conn.fetchval("SELECT 1 FROM nf_datasets LIMIT 1")


        endpoint = os.getenv("MINIO_ENDPOINT", "minio:9000")
        self.minio = Minio(
            endpoint,
            access_key=os.getenv("MINIO_ACCESS_KEY", "dataanalysis"),
            secret_key=os.getenv("MINIO_SECRET_KEY", "dataanalysis_pass"),
            secure=os.getenv("MINIO_SECURE", "false").lower() == "true",
        )
        # MinIO may report "started" before its HTTP API is ready.
        import asyncio
        for attempt in range(20):
            try:
                for bucket in (self.bucket_datasets, self.bucket_models):
                    if not self.minio.bucket_exists(bucket):
                        self.minio.make_bucket(bucket)
                break
            except Exception:
                if attempt == 19:
                    raise
                await asyncio.sleep(2)

        self.redis = redis.from_url(os.getenv("REDIS_URL", "redis://redis:6379/0"), decode_responses=True)
        await self.redis.ping()

        self.nats = NATS()
        await self.nats.connect(servers=[os.getenv("NATS_URL", "nats://nats:4222")])
        self.js = self.nats.jetstream()
        # A persistent stream keeps accepted training jobs if the worker is offline.
        try:
            await self.js.add_stream(name="NF_TRAINING", subjects=["training.requested"])
        except Exception:
            # Stream may already exist. Verify that it does before continuing.
            await self.js.stream_info("NF_TRAINING")

    async def close(self) -> None:
        # Close every client even if an earlier close operation raises.
        errors = []
        if self.nats is not None and self.nats.is_connected:
            try:
                await self.nats.drain()
            except Exception as exc:  # pragma: no cover - defensive shutdown path
                errors.append(exc)
        if self.redis is not None:
            try:
                await self.redis.aclose()
            except Exception as exc:  # pragma: no cover - defensive shutdown path
                errors.append(exc)
        if self.pool is not None:
            try:
                await self.pool.close()
            except Exception as exc:  # pragma: no cover - defensive shutdown path
                errors.append(exc)
        self.nats = self.js = self.redis = self.pool = self.minio = None
        if errors:
            raise RuntimeError("One or more infrastructure clients failed to close") from errors[0]

    async def save_dataset_metadata(self, record: dict) -> None:
        if not self.enabled:
            return
        object_name = f"{record['owner_id']}/{record['dataset_id']}.csv"
        import asyncio
        await asyncio.to_thread(self.minio.fput_object, self.bucket_datasets, object_name, str(record["path"]))
        try:
            async with self.pool.acquire() as conn:
                await conn.execute("""
                    INSERT INTO nf_datasets(id, owner_id, filename, object_name, rows_count, size_bytes, columns_json)
                    VALUES($1,$2,$3,$4,$5,$6,$7::jsonb)
                    ON CONFLICT(id) DO NOTHING
                """, record["dataset_id"], record["owner_id"], record["filename"],
                    object_name, record["rows"], record["size_bytes"],
                    json.dumps(record["columns"], ensure_ascii=False))
        except Exception:
            await asyncio.to_thread(self.minio.remove_object, self.bucket_datasets, object_name)
            raise

    async def register_task(self, task: dict) -> None:
        if not self.enabled:
            return
        async with self.pool.acquire() as conn:
            await conn.execute("""
                INSERT INTO nf_tasks(id,dataset_id,owner_id,status,total_epochs,payload)
                VALUES($1,$2,$3,$4,$5,$6::jsonb)
                ON CONFLICT(id) DO NOTHING
            """, task["task_id"], task["dataset_id"], task["owner_id"],
                task["status"], task["total_epochs"], "{}")
        await self.update_task(task["task_id"], task)

    async def claim_task(self, task_id: UUID, owner_id: str) -> bool:
        """Atomically claim a pending job; recover training jobs stale for 30 minutes."""
        if not self.enabled:
            return False
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                UPDATE nf_tasks
                   SET status='training', updated_at=NOW()
                 WHERE id=$1 AND owner_id=$2
                   AND (
                       status='pending'
                       OR (status='training' AND updated_at < NOW() - INTERVAL '30 minutes')
                   )
                RETURNING id
                """,
                task_id, owner_id,
            )
        return row is not None

    async def update_task(self, task_id: UUID, patch: dict) -> None:
        if not self.enabled:
            return
        status = patch.get("status")
        epoch = patch.get("current_epoch")
        payload = {k: v for k, v in patch.items()
                   if k not in {"task_id", "dataset_id", "owner_id", "status", "current_epoch", "total_epochs"}}
        async with self.pool.acquire() as conn:
            await conn.execute("""
                UPDATE nf_tasks SET
                    status=COALESCE($2,status),
                    current_epoch=COALESCE($3,current_epoch),
                    payload=payload || $4::jsonb,
                    updated_at=NOW()
                WHERE id=$1
            """, task_id, status, epoch, json.dumps(payload, default=str, ensure_ascii=False))
        if self.redis is not None:
            mapping = {"status": status or "", "current_epoch": str(epoch if epoch is not None else "")}
            if payload:
                mapping["payload"] = json.dumps(payload, default=str, ensure_ascii=False)
            await self.redis.hset(f"nf:task:{task_id}", mapping=mapping)
            await self.redis.expire(f"nf:task:{task_id}", 86400)

    async def get_dataset(self, dataset_id: UUID, owner_id: str, local_store) -> dict | None:
        """Load dataset metadata from PostgreSQL and restore its CSV from MinIO if needed."""
        if not self.enabled:
            return None
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """SELECT id, owner_id, filename, object_name, rows_count,
                          size_bytes, columns_json
                   FROM nf_datasets WHERE id=$1 AND owner_id=$2""",
                dataset_id, owner_id,
            )
        if row is None:
            return None
        path = local_store.datasets_dir / f"{dataset_id}.csv"
        if not path.is_file():
            await __import__("asyncio").to_thread(
                self.minio.fget_object, self.bucket_datasets,
                row["object_name"], str(path)
            )
        columns = row["columns_json"]
        if isinstance(columns, str):
            columns = json.loads(columns)
        record = {
            "dataset_id": row["id"], "filename": row["filename"],
            "path": path, "owner_id": row["owner_id"],
            "columns": columns, "rows": row["rows_count"],
            "size_bytes": row["size_bytes"],
        }
        with local_store.lock:
            local_store.datasets[dataset_id] = record
        return dict(record)

    async def list_datasets(self, owner_id: str, local_store) -> list[dict] | None:
        if not self.enabled:
            return None
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                """SELECT id, owner_id, filename, object_name, rows_count,
                          size_bytes, columns_json
                   FROM nf_datasets WHERE owner_id=$1 ORDER BY created_at DESC""",
                owner_id,
            )
        records = []
        for row in rows:
            dataset_id = row["id"]
            path = local_store.datasets_dir / f"{dataset_id}.csv"
            if not path.is_file():
                await __import__("asyncio").to_thread(
                    self.minio.fget_object, self.bucket_datasets,
                    row["object_name"], str(path)
                )
            columns = row["columns_json"]
            if isinstance(columns, str):
                columns = json.loads(columns)
            record = {
                "dataset_id": dataset_id, "filename": row["filename"],
                "path": path, "owner_id": row["owner_id"],
                "columns": columns, "rows": row["rows_count"],
                "size_bytes": row["size_bytes"],
            }
            with local_store.lock:
                local_store.datasets[dataset_id] = record
            records.append(dict(record))
        return records

    async def update_dataset_content(self, record: dict) -> None:
        """Synchronize a transformed local CSV and its metadata to MinIO/PostgreSQL."""
        if not self.enabled:
            return
        object_name = f"{record['owner_id']}/{record['dataset_id']}.csv"
        import asyncio
        await asyncio.to_thread(self.minio.fput_object, self.bucket_datasets, object_name, str(record["path"]))
        async with self.pool.acquire() as conn:
            await conn.execute(
                "UPDATE nf_datasets SET rows_count=$3, size_bytes=$4, columns_json=$5::jsonb WHERE id=$1 AND owner_id=$2",
                record["dataset_id"], record["owner_id"], record["rows"], record["size_bytes"],
                json.dumps(record["columns"], ensure_ascii=False),
            )

    async def rename_dataset_metadata(self, dataset_id: UUID, owner_id: str, filename: str) -> bool:
        if not self.enabled:
            return False
        async with self.pool.acquire() as conn:
            result = await conn.execute(
                "UPDATE nf_datasets SET filename=$3 WHERE id=$1 AND owner_id=$2",
                dataset_id, owner_id, filename,
            )
        return result.endswith("1")

    async def rename_dataset(self, dataset_id: UUID, owner_id: str, filename: str, local_store) -> dict | None:
        if not self.enabled:
            return None
        record = await self.get_dataset(dataset_id, owner_id, local_store)
        if record is None:
            return None
        await self.rename_dataset_metadata(dataset_id, owner_id, filename)
        record["filename"] = filename
        with local_store.lock:
            local_store.datasets[dataset_id]["filename"] = filename
        return record

    async def delete_dataset(self, dataset_id: UUID, owner_id: str, local_store) -> bool:
        if not self.enabled:
            return False
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                "SELECT object_name FROM nf_datasets WHERE id=$1 AND owner_id=$2",
                dataset_id, owner_id,
            )
            if row is None:
                return False
            # Delete the object before metadata; retain metadata if object removal fails.
            await __import__("asyncio").to_thread(
                self.minio.remove_object, self.bucket_datasets, row["object_name"]
            )
            await conn.execute("DELETE FROM nf_tasks WHERE dataset_id=$1 AND owner_id=$2",
                               dataset_id, owner_id)
            await conn.execute(
                "DELETE FROM nf_datasets WHERE id=$1 AND owner_id=$2",
                dataset_id, owner_id,
            )
        with local_store.lock:
            local_store.datasets.pop(dataset_id, None)
        (local_store.datasets_dir / f"{dataset_id}.csv").unlink(missing_ok=True)
        return True

    async def get_task(self, task_id: UUID, owner_id: str) -> dict | None:
        """Read durable task state and result from PostgreSQL."""
        if not self.enabled:
            return None
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """SELECT id, dataset_id, owner_id, status, current_epoch,
                          total_epochs, payload
                   FROM nf_tasks WHERE id=$1 AND owner_id=$2""",
                task_id, owner_id,
            )
        if row is None:
            return None
        payload = row["payload"] or {}
        if isinstance(payload, str):
            payload = json.loads(payload)
        return {
            "task_id": row["id"], "dataset_id": row["dataset_id"],
            "owner_id": row["owner_id"], "status": row["status"],
            "current_epoch": row["current_epoch"],
            "total_epochs": row["total_epochs"], **payload,
        }

    async def download_model_artifact(self, task_id: UUID, filename: str, destination: Path) -> bool:
        if not self.enabled:
            return False
        object_name = f"{task_id}/{filename}"
        try:
            await __import__("asyncio").to_thread(
                self.minio.fget_object, self.bucket_models,
                object_name, str(destination)
            )
            return destination.is_file()
        except Exception:
            return False

    async def request_cancel(self, task_id: UUID, owner_id: str) -> str | None:
        """Request cancellation without allowing one owner to cancel another owner's job."""
        if not self.enabled:
            return None
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """UPDATE nf_tasks
                   SET status=CASE WHEN status='pending' THEN 'cancelled' ELSE status END,
                       payload=CASE WHEN status='pending'
                           THEN payload || '{"error":"Cancelled by user"}'::jsonb
                           ELSE payload END,
                       updated_at=NOW()
                   WHERE id=$1 AND owner_id=$2
                   RETURNING status""",
                task_id, owner_id,
            )
        if row is None:
            return None
        status = row["status"]
        if status == "training":
            await self.redis.set(f"nf:cancel:{task_id}", "1", ex=86400)
            return "cancellation_requested"
        return status

    async def is_cancel_requested(self, task_id: UUID) -> bool:
        if not self.enabled or self.redis is None:
            return False
        return bool(await self.redis.exists(f"nf:cancel:{task_id}"))

    async def clear_cancel_request(self, task_id: UUID) -> None:
        if self.enabled and self.redis is not None:
            await self.redis.delete(f"nf:cancel:{task_id}")

    async def mark_stale_tasks_failed(self, stale_minutes: int = 60) -> int:
        """Mark jobs whose worker heartbeat expired; they can be retried by queue policy."""
        if not self.enabled:
            return 0
        async with self.pool.acquire() as conn:
            result = await conn.execute(
                """UPDATE nf_tasks
                   SET status='failed',
                       payload=payload || '{"error":"Worker heartbeat expired"}'::jsonb,
                       updated_at=NOW()
                   WHERE status='training'
                     AND updated_at < NOW() - ($1 * INTERVAL '1 minute')""",
                stale_minutes,
            )
        try:
            return int(result.rsplit(" ", 1)[-1])
        except (ValueError, AttributeError):
            return 0

    async def publish(self, subject: str, payload: dict) -> None:
        if self.enabled and self.nats is not None:
            await self.nats.publish(subject, json.dumps(payload, default=str).encode("utf-8"))

    async def enqueue_training(self, payload: dict) -> None:
        """Persist a training job in the NATS JetStream stream."""
        if not self.enabled:
            raise RuntimeError("NATS queue is available only when INFRA_ENABLED=true")
        if self.js is None:
            raise RuntimeError("NATS JetStream is not connected")
        await self.js.publish(
            "training.requested",
            json.dumps(payload, default=str, ensure_ascii=False).encode("utf-8"),
        )

    async def save_model_artifacts(self, task_id: UUID, result: dict) -> None:
        if not self.enabled:
            return
        for key in ("model_path", "scaler_path"):
            path = Path(result[key])
            if path.is_file():
                import asyncio
                await asyncio.to_thread(
                    self.minio.fput_object, self.bucket_models,
                    f"{task_id}/{path.name}", str(path)
                )

    async def save_analysis_model(self, model_id: str, owner_id: str, result: dict, path: Path) -> None:
        """Persist a classical-analysis model artifact in MinIO and register it in nf_models."""
        if not self.enabled:
            return
        import asyncio
        object_name = f"{owner_id}/analysis/{model_id}.joblib"
        await asyncio.to_thread(self.minio.fput_object, self.bucket_models, object_name, str(path))
        try:
            async with self.pool.acquire() as conn:
                await conn.execute("""
                    INSERT INTO nf_models(id, owner_id, model_type, task_type, features_json, target_column, metrics_json, object_name)
                    VALUES($1::uuid,$2,$3,$4,$5::jsonb,$6,$7::jsonb,$8)
                    ON CONFLICT(id) DO NOTHING
                """, model_id, owner_id, result["model_type"], result["task_type"],
                    json.dumps(result["feature_columns"], ensure_ascii=False),
                    result["target_column"], json.dumps(result.get("metrics", {}), ensure_ascii=False), object_name)
        except Exception:
            # Keep MinIO and PostgreSQL consistent: no row without an artifact.
            await asyncio.to_thread(self.minio.remove_object, self.bucket_models, object_name)
            raise

    async def restore_analysis_model(self, model_id: str, owner_id: str, models_dir: Path) -> bool:
        """Download a persisted analysis model and rebuild local metadata for analysis.predict."""
        if not self.enabled:
            return False
        import asyncio
        try:
            UUID(model_id)
        except ValueError:
            return False
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow(
                """SELECT model_type, task_type, features_json, target_column, object_name
                   FROM nf_models WHERE id=$1::uuid AND owner_id=$2""",
                model_id, owner_id)
        if row is None:
            return False
        models_dir.mkdir(parents=True, exist_ok=True)
        local_path = models_dir / f"{model_id}.joblib"
        if not local_path.is_file():
            await asyncio.to_thread(self.minio.fget_object, self.bucket_models, row["object_name"], str(local_path))
        # Same metadata format as analysis.train_model so predict() can load the model.
        record = {"owner_id": owner_id, "path": str(local_path), "features": _parse_feature_list(row["features_json"]),
                  "target": row["target_column"], "model_type": row["model_type"], "task_type": row["task_type"]}
        (models_dir / f"{model_id}.json").write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        return True

    async def check_ready(self) -> dict[str, Any]:
        """Actively probe dependencies; health() only reports connection objects."""
        checks: dict[str, bool] = {
            "postgres": False, "minio": False, "redis": False,
            "nats": False, "jetstream": False, "keycloak": False,
        }
        if not self.enabled:
            return {"ready": True, "mode": "local", "checks": checks}
        if self.pool is not None:
            try:
                async with self.pool.acquire() as conn:
                    await conn.fetchval("SELECT 1")
                checks["postgres"] = True
            except Exception:
                pass
        if self.minio is not None:
            try:
                import asyncio
                checks["minio"] = await asyncio.to_thread(
                    self.minio.bucket_exists, self.bucket_datasets
                )
            except Exception:
                pass
        if self.redis is not None:
            try:
                checks["redis"] = bool(await self.redis.ping())
            except Exception:
                pass
        if self.nats is not None:
            checks["nats"] = bool(self.nats.is_connected)
        if self.js is not None:
            try:
                await self.js.stream_info("NF_TRAINING")
                checks["jetstream"] = True
            except Exception:
                pass
        jwks_url = os.getenv("KEYCLOAK_JWKS_URL")
        if jwks_url:
            try:
                import asyncio
                from urllib.request import urlopen
                def probe_keycloak() -> bool:
                    with urlopen(jwks_url, timeout=3) as response:
                        return response.status == 200
                checks["keycloak"] = await asyncio.to_thread(probe_keycloak)
            except Exception:
                pass
        required = ["postgres", "minio", "redis", "nats", "jetstream"]
        if os.getenv("AUTH_ENABLED", "false").lower() in {"1", "true", "yes", "on"}:
            required.append("keycloak")
        else:
            checks["keycloak"] = True  # Authentication is explicitly disabled.
        return {"ready": all(checks[name] for name in required), "mode": "infrastructure", "checks": checks}

    def health(self) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "postgres": self.pool is not None,
            "minio": self.minio is not None,
            "redis": self.redis is not None,
            "nats": bool(self.nats is not None and self.nats.is_connected),
            "jetstream": self.js is not None,
        }


infra = Infrastructure()
