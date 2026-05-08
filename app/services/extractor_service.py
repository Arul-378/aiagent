"""
Part 1 — Architecture component extractor service.

Fixes from original:
  1. Uses unified LLM client (llm_client.py) — no LangChain dependency.
  2. Scratchpad block stripped from response before JSON parsing.
  3. JSON parser returns full raw output on failure, not first 500 chars.
  4. Model rejection (status=rejected) raises a typed exception, not silent pass.
  5. run_id assigned at extraction start — used for output file naming.
  6. Post-parse schema drift detection: missing top-level keys are logged.
"""
import json
import logging
import re
import uuid
from typing import Any

from app.core.exceptions import ExtractionRejectedError, JSONParseError, LLMError
from app.prompts.extractor_prompt import EXTRACTOR_SYSTEM_PROMPT, EXTRACTOR_USER_PROMPT
from app.services.llm_client import call_vision_llm
from app.services.image_validator import validate_upload
from app.services.output_writer import save_extraction

logger = logging.getLogger(__name__)

# Expected top-level keys — used to detect LLM schema drift
_EXPECTED_KEYS = {
    "status", "scanSummary", "metadata", "architecture",
    "components", "connections", "boundaries", "security",
    "aiMlSpecific", "operations", "techStack", "arbFindings",
}


def _parse_response(raw: str) -> dict[str, Any]:
    """
    Strip scratchpad, strip markdown fences, parse JSON.
    On failure: logs the FULL raw response and raises JSONParseError.
    """
    # Remove <scratchpad>…</scratchpad> reasoning block
    cleaned = re.sub(r"<scratchpad>.*?</scratchpad>", "", raw, flags=re.DOTALL)

    # Strip markdown fences
    cleaned = cleaned.strip()
    if cleaned.startswith("```"):
        cleaned = "\n".join(
            line for line in cleaned.splitlines()
            if not line.strip().startswith("```")
        ).strip()

    # Find outermost JSON object
    start = cleaned.find("{")
    end   = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        cleaned = cleaned[start:end + 1]

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as exc:
        logger.error(
            "JSON parse failed: %s\nFULL raw response (%d chars):\n%s",
            exc, len(raw), raw,   # log full response, not truncated
        )
        raise JSONParseError(f"LLM did not return valid JSON: {exc}") from exc


def _check_schema_drift(result: dict, run_id: str) -> None:
    """Warn if LLM dropped any expected top-level keys."""
    missing = _EXPECTED_KEYS - set(result.keys())
    if missing:
        logger.warning(
            "run_id=%s Schema drift detected — LLM omitted keys: %s",
            run_id, missing,
        )


def run_extraction(
    file_bytes: bytes,
    filename: str,
    content_type: str,
) -> tuple[dict[str, Any], str, list[str]]:
    """
    Full extraction pipeline.

    Args:
        file_bytes:    Raw uploaded image bytes.
        filename:      Original filename (for logging).
        content_type:  MIME type string.

    Returns:
        (result_dict, run_id, output_file_paths)

    Raises:
        UnsupportedFileTypeError, FileTooLargeError, ImageValidationError  — from validator
        ExtractionRejectedError  — if LLM rejects the image as invalid
        LLMError                 — if LLM call fails after retries
        JSONParseError           — if LLM output cannot be parsed
    """
    run_id = str(uuid.uuid4())
    logger.info("run_id=%s Starting extraction: file=%s size=%d bytes",
                run_id, filename, len(file_bytes))

    # Guardrail 1: local pre-validation
    image_info = validate_upload(filename, content_type, file_bytes)
    logger.info(
        "run_id=%s Image validated: %dx%d px, variance=%.1f",
        run_id,
        image_info.width,
        image_info.height,
        image_info.pixel_variance,
    )

    # LLM call
    raw = call_vision_llm(
        system_prompt=EXTRACTOR_SYSTEM_PROMPT,
        user_prompt=EXTRACTOR_USER_PROMPT,
        image_bytes=file_bytes,
        mime_type=image_info.mime_type,
    )

    # Parse
    result = _parse_response(raw)

    # Guardrail 2: check if LLM rejected the image
    if result.get("status") == "rejected":
        logger.warning(
            "run_id=%s LLM rejected image: reason=%s message=%s",
            run_id,
            result.get("reason"),
            result.get("message"),
        )
        raise ExtractionRejectedError(
            f"LLM rejected the diagram: {result.get('reason')} — {result.get('message')}"
        )

    # Schema drift check
    _check_schema_drift(result, run_id)

    # Save locally
    output_files = save_extraction(run_id, result)

    component_count = len(result.get("components", []))
    arb_count       = len(result.get("arbFindings", []))
    logger.info(
        "run_id=%s Extraction complete: components=%d arb_findings=%d",
        run_id, component_count, arb_count,
    )

    return result, run_id, output_files