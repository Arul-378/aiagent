"""
Structured logging setup.
Uses Python stdlib — no extra dependencies.
Format is machine-readable enough for Azure Monitor / Log Analytics ingestion.
"""
import logging
import sys


def configure_logging(level: int = logging.INFO) -> None:
    fmt = "%(asctime)s  %(levelname)-8s  %(name)s  %(message)s"
    datefmt = "%Y-%m-%d %H:%M:%S"

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(fmt=fmt, datefmt=datefmt))

    root = logging.getLogger()
    root.setLevel(level)

    # Remove any handlers added by earlier basicConfig calls
    root.handlers.clear()
    root.addHandler(handler)

    # Silence chatty third-party loggers
    for noisy in ("httpx", "httpcore", "openai", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)