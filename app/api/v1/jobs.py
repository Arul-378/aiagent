"""
GET /api/v1/jobs/{job_id}
Poll for evaluation job status and results.
"""
from fastapi import APIRouter
from app.services.job_store import JobStore

router = APIRouter()


@router.get(
    "/jobs/{job_id}",
    summary="Poll evaluation job status",
    description=(
        "Returns the current status of an async evaluation job.\n\n"
        "| status  | Meaning |\n"
        "|---------|----------|\n"
        "| `pending` | Queued, not yet started |\n"
        "| `running` | Extraction and evaluation in progress |\n"
        "| `done` | Complete — `result` contains the full report |\n"
        "| `failed` | Error — check the `error` field |\n\n"
        "When `status=done`, `output_files` lists all local files written."
    ),
)
async def get_job(job_id: str):
    record = await JobStore.get(job_id)
    return {
        "job_id":       record.job_id,
        "status":       record.status,
        "result":       record.result,
        "error":        record.error,
        "output_files": record.output_files,
    }