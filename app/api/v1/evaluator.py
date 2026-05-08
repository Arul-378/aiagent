"""
POST /api/v1/evaluate
Async evaluation — accepts source JSON + baseline image,
returns job_id immediately, runs evaluation in background thread.

POST /api/v1/evaluate/sync
Synchronous variant — blocks until evaluation completes.
Useful for scripting and notebook usage.
"""
import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor

from fastapi import APIRouter, BackgroundTasks, File, Form, UploadFile, status

from app.core.exceptions import JSONParseError
from app.models.schemas import JobStatus
from app.services.evaluator_service import run_evaluation
from app.services.job_store import JobStore

router = APIRouter()
logger = logging.getLogger(__name__)
_executor = ThreadPoolExecutor(max_workers=4)


async def _run_evaluation_background(
    job_id: str,
    source_json: dict,
    baseline_bytes: bytes,
    baseline_filename: str,
    baseline_content_type: str,
) -> None:
    """Background coroutine — runs evaluation in thread pool, updates job store."""
    await JobStore.set_running(job_id)
    try:
        loop = asyncio.get_event_loop()
        result, run_id, output_files = await loop.run_in_executor(
            _executor,
            run_evaluation,
            source_json,
            baseline_bytes,
            baseline_filename,
            baseline_content_type,
        )
        await JobStore.set_done(job_id, result, output_files)
    except Exception as exc:
        logger.exception("job_id=%s Evaluation failed: %s", job_id, exc)
        await JobStore.set_failed(job_id, str(exc))


@router.post(
    "/evaluate",
    summary="Evaluate architecture against baseline (async)",
    description=(
        "Upload the **source JSON** (output from `/extract`) and the **baseline diagram image**. "
        "Returns a `job_id` immediately. Poll `GET /api/v1/jobs/{job_id}` for results.\n\n"
        "The evaluation engine:\n"
        "1. Extracts and normalizes baseline components from the image.\n"
        "2. Extracts and normalizes source components from the JSON.\n"
        "3. Computes matched / missing / extra counts.\n"
        "4. Scores all 11 pillars in Python (not by the LLM — eliminates arithmetic errors).\n"
        "5. Determines APPROVED / CONDITIONAL / REJECTED by rule, not by LLM guess.\n"
        "6. Saves 5 output files locally: baseline.json, source.json, evaluation.json, "
        "ui_dashboard.json, full_result.json."
    ),
    status_code=status.HTTP_202_ACCEPTED,
)
async def evaluate_async(
    background_tasks: BackgroundTasks,
    baseline_diagram: UploadFile = File(
        ...,
        description="Approved baseline architecture diagram. PNG, JPG, or WEBP. Max 20 MB.",
    ),
    source_json_file: UploadFile = File(
        ...,
        description=(
            "JSON file output from the /extract endpoint "
            "(the extraction.json saved in the output directory)."
        ),
    ),
):
    """
    **Returns HTTP 202 immediately. Poll `/api/v1/jobs/{job_id}` for the report.**
    """
    import json as _json

    baseline_bytes = await baseline_diagram.read()
    source_raw     = await source_json_file.read()

    try:
        source_json = _json.loads(source_raw)
    except _json.JSONDecodeError as exc:
        raise JSONParseError(f"source_json_file is not valid JSON: {exc}") from exc

    job_id = await JobStore.create()

    background_tasks.add_task(
        _run_evaluation_background,
        job_id=job_id,
        source_json=source_json,
        baseline_bytes=baseline_bytes,
        baseline_filename=baseline_diagram.filename or "baseline",
        baseline_content_type=baseline_diagram.content_type or "image/png",
    )

    return {
        "job_id":    job_id,
        "status":    JobStatus.PENDING,
        "message":   "Evaluation started. Poll /api/v1/jobs/{job_id} for results.",
        "poll_url":  f"/api/v1/jobs/{job_id}",
    }


@router.post(
    "/evaluate/sync",
    summary="Evaluate architecture against baseline (synchronous)",
    description=(
        "Same as `/evaluate` but **blocks until the evaluation completes** "
        "(typically 2–5 minutes). "
        "Useful for Jupyter notebooks and scripted pipelines where polling is inconvenient."
    ),
    status_code=status.HTTP_200_OK,
)
async def evaluate_sync(
    baseline_diagram: UploadFile = File(...),
    source_json_file: UploadFile = File(...),
):
    import json as _json

    baseline_bytes = await baseline_diagram.read()
    source_raw     = await source_json_file.read()

    try:
        source_json = _json.loads(source_raw)
    except _json.JSONDecodeError as exc:
        raise JSONParseError(f"source_json_file is not valid JSON: {exc}") from exc

    loop = asyncio.get_event_loop()
    result, run_id, output_files = await loop.run_in_executor(
        _executor,
        run_evaluation,
        source_json,
        baseline_bytes,
        baseline_diagram.filename or "baseline",
        baseline_diagram.content_type or "image/png",
    )

    return {
        "run_id":        run_id,
        "output_files":  output_files,
        "result":        result,
    }