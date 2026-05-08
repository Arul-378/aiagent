"""
POST /api/v1/extract
Synchronous extraction — suitable for diagrams up to ~10 MB.
Returns the full extraction JSON immediately.
"""
import logging

from fastapi import APIRouter, File, UploadFile, status

from app.services.extractor_service import run_extraction

router = APIRouter()
logger = logging.getLogger(__name__)


@router.post(
    "/extract",
    summary="Extract components from an architecture diagram",
    description=(
        "Upload a PNG, JPG, or WEBP architecture diagram. "
        "Returns a structured JSON document containing all identified components, "
        "connections, security posture analysis, and ARB findings. "
        "Also saves `extraction.json` and `arb_findings.md` to the local output directory."
    ),
    status_code=status.HTTP_200_OK,
    response_description=(
        "Extraction result with run_id, component count, ARB finding count, "
        "output file path, and the full result JSON."
    ),
)
async def extract_diagram(
    diagram: UploadFile = File(
        ...,
        description=(
            "Architecture diagram image. "
            "Accepted formats: PNG, JPG, WEBP. Maximum size: 20 MB."
        ),
    ),
):
    """
    **Synchronous endpoint — blocks until LLM returns (typically 1–3 minutes).**

    The LLM performs a 5-pass systematic scan of the diagram:
    - Pass 1: Label inventory (reads every text label first)
    - Pass 2: Spatial sweep (top-left → bottom-right)
    - Pass 3: Layer sweep (External → Network → Compute → Data → Observability → Security)
    - Pass 4: Detail sweep (side panels, HA duplicates, connectors)
    - Pass 5: Connection sweep (traces every arrow)

    Returns `status=rejected` with HTTP 422 if the image is blank, non-technical,
    or too low quality to extract.

    Output files are saved locally under `OUTPUT_DIR/{run_id}/`.
    """
    file_bytes   = await diagram.read()
    content_type = diagram.content_type or "image/png"
    filename     = diagram.filename or "diagram"

    result, run_id, output_files = run_extraction(file_bytes, filename, content_type)

    return {
        "run_id":             run_id,
        "status":             result.get("status", "success"),
        "component_count":    len(result.get("components", [])),
        "arb_finding_count":  len(result.get("arbFindings", [])),
        "output_files":       output_files,
        "result":             result,
    }