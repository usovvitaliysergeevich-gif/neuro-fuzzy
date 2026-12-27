"""Independent NATS JetStream worker for ANFIS training jobs.

Run with:
    python -m app.neuro_fuzzy_service.worker
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
from uuid import UUID

from app.neuro_fuzzy_service.api.infrastructure import infra
from app.neuro_fuzzy_service.api.service import run_training
from app.neuro_fuzzy_service.api.storage import store

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("neuro_fuzzy.worker")


async def process_message(message) -> None:
    """Validate a queued job, restore its CSV, and execute ANFIS training."""
    try:
        job = json.loads(message.data.decode("utf-8"))
        task_id = UUID(job["task_id"])
        dataset_id = UUID(job["dataset_id"])
        owner_id = str(job["owner_id"])
        config = job["config"]
        if not isinstance(config, dict):
            raise ValueError("Job config must be a JSON object")
    except Exception:
        logger.exception("Invalid training message; acknowledging malformed job")
        await message.ack()
        return

    existing = await infra.get_task(task_id, owner_id)
    if existing and existing.get("status") == "completed":
        logger.info("Task %s is already completed; skipping duplicate", task_id)
        await message.ack()
        return

    claimed = await infra.claim_task(task_id, owner_id)
    if not claimed:
        status = existing.get("status") if existing else None
        if status == "training":
            # Keep the durable message alive: the current worker may still be
            # training, or the previous worker may have crashed. Once the DB
            # claim becomes stale (30 min), a redelivery can reclaim the job.
            logger.info("Task %s is currently claimed; delaying redelivery", task_id)
            await message.nak(delay=60)
        else:
            logger.info("Task %s is already terminal or unavailable; acknowledging", task_id)
            await message.ack()
        return
    task = {
        "task_id": task_id,
        "dataset_id": dataset_id,
        "owner_id": owner_id,
        "status": "training",
        "current_epoch": 0,
        "total_epochs": int(config["epochs"]),
        "error": None,
    }
    store.put_task(task_id, task)
    await infra.update_task(task_id, task)
    dataset = await infra.get_dataset(dataset_id, owner_id, store)
    if dataset is None:
        failed = {"status": "failed", "error": "Dataset not found in persistent storage"}
        store.put_task(task_id, failed)
        await infra.update_task(task_id, failed)
        await infra.publish("training.events", {
            "task_id": str(task_id), "status": "failed",
            "error": failed["error"],
        })
        await message.ack()
        return

    logger.info("Starting task %s (%s epochs)", task_id, config["epochs"])
    async def cancel_check() -> bool:
        return await infra.is_cancel_requested(task_id)

    async def keep_delivery_alive():
        # JetStream redelivers unacknowledged messages after AckWait. Extend
        # the lease while a long-running ANFIS training job is active.
        while True:
            await asyncio.sleep(15)
            await message.in_progress()

    heartbeat = asyncio.create_task(keep_delivery_alive())
    try:
        await run_training(task_id, dataset, config, cancel_check=cancel_check)
    finally:
        heartbeat.cancel()
        try:
            await heartbeat
        except asyncio.CancelledError:
            pass

    final = await infra.get_task(task_id, owner_id)
    if final and final.get("status") == "completed":
        logger.info("Task %s completed", task_id)
    else:
        logger.error("Task %s finished with status %s", task_id,
                     final.get("status") if final else "unknown")
    # run_training records both success and failure in durable storage.
    await message.ack()


async def _handle_with_retry(message) -> None:
    """Retry transient failures with bounded exponential delay."""
    max_attempts = int(os.getenv("WORKER_MAX_ATTEMPTS", "5"))
    try:
        await process_message(message)
    except Exception as exc:
        try:
            delivered = message.metadata.num_delivered
        except Exception:
            delivered = 1
        if delivered >= max_attempts:
            logger.exception("Task exceeded %s delivery attempts; marking failed", max_attempts)
            try:
                job = json.loads(message.data.decode("utf-8"))
                task_id = UUID(job["task_id"])
                await infra.update_task(task_id, {
                    "status": "failed",
                    "error": f"Worker failed after {delivered} attempts: {exc}",
                })
                await infra.publish("training.events", {
                    "task_id": str(task_id), "status": "failed",
                    "error": "Maximum worker attempts exceeded",
                })
                await message.ack()
            except Exception:
                logger.exception("Could not persist terminal worker failure")
                await message.nak(delay=30)
        else:
            # Release the DB claim so the redelivered message can be claimed
            # immediately instead of waiting for the 30-minute stale-claim TTL.
            try:
                job = json.loads(message.data.decode("utf-8"))
                await infra.update_task(UUID(job["task_id"]), {
                    "status": "pending", "last_worker_error": str(exc),
                })
            except Exception:
                logger.exception("Could not release failed task claim")
            delay = min(5 * (2 ** max(delivered - 1, 0)), 120)
            logger.warning("Worker attempt %s/%s failed; retry in %ss: %s",
                           delivered, max_attempts, delay, exc)
            await message.nak(delay=delay)


async def run_worker() -> None:
    if not infra.enabled:
        raise RuntimeError("Training Worker requires INFRA_ENABLED=true")
    try:
        await infra.connect()
    except BaseException:
        # A failed startup can still leave some clients connected.
        await infra.close()
        raise
    max_concurrent = max(1, int(os.getenv("WORKER_CONCURRENCY", "1")))
    semaphore = asyncio.Semaphore(max_concurrent)
    active: set[asyncio.Task] = set()

    async def guarded(message):
        async with semaphore:
            await _handle_with_retry(message)

    try:
        subscription = await infra.js.pull_subscribe(
            "training.requested",
            durable="nf-training-workers",
            stream="NF_TRAINING",
        )
        logger.info("Worker is listening; concurrency=%s", max_concurrent)
        while True:
            if len(active) >= max_concurrent:
                await asyncio.sleep(0.05)
                continue
            capacity = max_concurrent - len(active)
            try:
                messages = await subscription.fetch(batch=capacity, timeout=2)
            except asyncio.TimeoutError:
                messages = []
            except Exception as exc:
                if "timeout" in str(exc).lower():
                    messages = []
                else:
                    logger.exception("NATS fetch failed: %s", exc)
                    await asyncio.sleep(2)
                    continue
            for message in messages:
                task = asyncio.create_task(guarded(message))
                active.add(task)
                task.add_done_callback(active.discard)
            if active:
                await asyncio.sleep(0.05)
    finally:
        if active:
            await asyncio.gather(*active, return_exceptions=True)
        await infra.close()


def main() -> None:
    try:
        asyncio.run(run_worker())
    except KeyboardInterrupt:
        logger.info("Worker stopped")


if __name__ == "__main__":
    main()
