"""
In-memory async job store for background evaluation tasks.
Thread-safe via asyncio.Lock.

Production note: Replace with Redis for multi-worker deployments.
The interface is identical — swap the backend, not the callers.
"""
import asyncio
import logging
import time
import uuid
from typing import Any, Optional

from app.core.config import settings
from app.core.exceptions import JobNotFoundError
from app.models.schemas import JobRecord, JobStatus

logger = logging.getLogger(__name__)


class JobStore:
    _store: dict[str, JobRecord] = {}
    _lock: asyncio.Lock = asyncio.Lock()

    @classmethod
    async def create(cls) -> str:
        job_id = str(uuid.uuid4())
        now = time.time()
        async with cls._lock:
            cls._store[job_id] = JobRecord(
                job_id=job_id,
                status=JobStatus.PENDING,
                created_at=now,
                updated_at=now,
            )
        logger.info("Job created: %s", job_id)
        return job_id

    @classmethod
    async def get(cls, job_id: str) -> JobRecord:
        async with cls._lock:
            record = cls._store.get(job_id)
        if record is None:
            raise JobNotFoundError(f"Job '{job_id}' not found or expired.")
        return record

    @classmethod
    async def set_running(cls, job_id: str) -> None:
        async with cls._lock:
            cls._store[job_id].status = JobStatus.RUNNING
            cls._store[job_id].updated_at = time.time()

    @classmethod
    async def set_done(
        cls,
        job_id: str,
        result: dict[str, Any],
        output_files: list[str],
    ) -> None:
        async with cls._lock:
            cls._store[job_id].status = JobStatus.DONE
            cls._store[job_id].result = result
            cls._store[job_id].output_files = output_files
            cls._store[job_id].updated_at = time.time()
        logger.info("Job done: %s", job_id)

    @classmethod
    async def set_failed(cls, job_id: str, error: str) -> None:
        async with cls._lock:
            cls._store[job_id].status = JobStatus.FAILED
            cls._store[job_id].error = error
            cls._store[job_id].updated_at = time.time()
        logger.warning("Job failed: %s — %s", job_id, error)

    @classmethod
    async def evict_expired(cls, ttl_seconds: int = 3600) -> int:
        """Remove records older than ttl_seconds. Call from a scheduler."""
        cutoff = time.time() - ttl_seconds
        async with cls._lock:
            expired = [k for k, v in cls._store.items() if v.created_at < cutoff]
            for k in expired:
                del cls._store[k]
        if expired:
            logger.info("Evicted %d expired jobs", len(expired))
        return len(expired)