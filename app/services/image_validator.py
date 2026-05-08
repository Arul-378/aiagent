"""
Local image pre-validation guardrail — direct port of the original
validate_image_locally() with these improvements:
  1. Returns a structured dataclass instead of a (bool, str) tuple.
  2. Raises typed domain exceptions so callers don't check return values.
  3. MIME type resolution is centralised here.
  4. PIL import failure is handled gracefully with a warning, not a print().
"""
import logging
from dataclasses import dataclass
from pathlib import Path

from app.core.exceptions import (
    FileTooLargeError,
    ImageValidationError,
    UnsupportedFileTypeError,
)
from app.core.config import settings

logger = logging.getLogger(__name__)

ALLOWED_MIME_TYPES: dict[str, str] = {
    "image/png":  ".png",
    "image/jpeg": ".jpg",
    "image/webp": ".webp",
}

# Try to import PIL — it's optional for the API to start,
# but image quality checks are skipped if unavailable.
try:
    from PIL import Image
    import numpy as np
    _PIL_AVAILABLE = True
except ImportError:
    _PIL_AVAILABLE = False
    logger.warning(
        "Pillow/numpy not installed — pixel-level image quality checks disabled. "
        "Run: pip install Pillow numpy"
    )


@dataclass
class ImageInfo:
    mime_type: str
    size_bytes: int
    width: int = 0
    height: int = 0
    pixel_variance: float = 0.0


def validate_upload(
    filename: str,
    content_type: str,
    file_bytes: bytes,
) -> ImageInfo:
    """
    Validate an uploaded image file.

    Checks (in order):
      1. MIME type is in the allowed set.
      2. File size within configured limits.
      3. If PIL available: dimensions ≥ 100×100, pixel variance > 5 (not blank).

    Returns ImageInfo on success.
    Raises a typed domain exception on any failure.
    """
    # 1. MIME type
    if content_type not in ALLOWED_MIME_TYPES:
        raise UnsupportedFileTypeError(
            f"'{content_type}' is not supported. "
            f"Allowed types: {', '.join(ALLOWED_MIME_TYPES)}"
        )

    # 2. File size
    size = len(file_bytes)
    if size < 1_000:
        raise ImageValidationError(
            f"File too small ({size} bytes) — likely empty or corrupted."
        )
    if size > settings.MAX_UPLOAD_BYTES:
        raise FileTooLargeError(
            f"File is {size / 1_048_576:.1f} MB — "
            f"maximum allowed is {settings.MAX_UPLOAD_MB} MB."
        )

    info = ImageInfo(mime_type=content_type, size_bytes=size)

    # 3. PIL quality checks
    if _PIL_AVAILABLE:
        try:
            import io
            img = Image.open(io.BytesIO(file_bytes))
            info.width, info.height = img.size

            if info.width < 100 or info.height < 100:
                raise ImageValidationError(
                    f"Image too small: {info.width}×{info.height} px "
                    f"(minimum 100×100)."
                )

            arr = np.array(img.convert("RGB"))
            info.pixel_variance = float(arr.std())

            if info.pixel_variance < 5.0:
                raise ImageValidationError(
                    f"Image appears blank or empty "
                    f"(pixel variance: {info.pixel_variance:.1f})."
                )

            logger.info(
                "Image validated: %dx%d px, variance=%.1f, size=%d bytes",
                info.width, info.height, info.pixel_variance, size,
            )
        except (ImageValidationError, FileTooLargeError):
            raise
        except Exception as exc:
            raise ImageValidationError(f"Cannot read image: {exc}") from exc
    else:
        logger.warning(
            "PIL unavailable — skipping pixel-level checks for %s (%d bytes)",
            filename, size,
        )

    return info