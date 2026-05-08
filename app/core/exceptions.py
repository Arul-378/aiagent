"""
Domain exceptions and FastAPI global handlers.
Every domain error maps to a specific HTTP status so callers never
receive a generic 500 for a preventable condition.
"""
import logging

from fastapi import FastAPI, Request, status
from fastapi.responses import JSONResponse

logger = logging.getLogger(__name__)


# ── Domain errors ─────────────────────────────────────────────────────────────

class ArchValidatorError(Exception):
    """Base. Subclasses declare their own status_code and default detail."""
    status_code: int = 500
    detail: str = "An unexpected error occurred."

    def __init__(self, detail: str | None = None):
        self.detail = detail or self.__class__.detail
        super().__init__(self.detail)


class UnsupportedFileTypeError(ArchValidatorError):
    status_code = 422
    detail = "File type not supported. Upload PNG, JPG, JPEG, or WEBP."


class FileTooLargeError(ArchValidatorError):
    status_code = 413
    detail = "File exceeds maximum allowed size."


class ImageValidationError(ArchValidatorError):
    """Raised when local PIL guardrail rejects the image."""
    status_code = 422
    detail = "Image failed local validation."


class LLMError(ArchValidatorError):
    """Raised when the LLM call fails after all retries."""
    status_code = 502
    detail = "LLM call failed after maximum retries."


class JSONParseError(ArchValidatorError):
    """Raised when LLM output cannot be parsed as JSON."""
    status_code = 502
    detail = "LLM returned non-parseable output."


class JobNotFoundError(ArchValidatorError):
    status_code = 404
    detail = "Job ID not found or has expired."


class ExtractionRejectedError(ArchValidatorError):
    """Raised when the LLM itself rejects the image (blank, non-technical, etc.)."""
    status_code = 422
    detail = "LLM rejected the diagram as invalid."


# ── Registration ──────────────────────────────────────────────────────────────

def register_exception_handlers(app: FastAPI) -> None:

    @app.exception_handler(ArchValidatorError)
    async def domain_handler(request: Request, exc: ArchValidatorError):
        logger.warning(
            "Domain error [%s] on %s: %s",
            exc.__class__.__name__, request.url.path, exc.detail,
        )
        return JSONResponse(
            status_code=exc.status_code,
            content={"error": exc.__class__.__name__, "detail": exc.detail},
        )

    @app.exception_handler(Exception)
    async def unhandled_handler(request: Request, exc: Exception):
        logger.exception("Unhandled error on %s", request.url.path)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"error": "InternalServerError", "detail": "Unexpected server error."},
        )