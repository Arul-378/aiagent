"""
Architecture Diagram Validator — FastAPI application entrypoint.
"""
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.v1 import extractor, evaluator, jobs
from app.core.config import settings
from app.core.exceptions import register_exception_handlers
from app.core.logging_config import configure_logging
from app.core.middleware import RequestIDMiddleware, TimingMiddleware
from app.services.output_writer import ensure_output_dir


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    ensure_output_dir()

    # ── Log model profile at startup so operators know which generation
    #    was detected BEFORE the first real request hits the LLM ──────────────
    from app.services.llm_client import get_model_profile
    profile = get_model_profile()
    logging.getLogger(__name__).info(
        "Model profile loaded: deployment='%s' generation=%s "
        "token_param='%s' json_mode=%s temperature_supported=%s",
        settings.AZURE_OPENAI_DEPLOYMENT,
        profile.generation.name,
        profile.token_param,
        profile.supports_json_object,
        profile.supports_temperature,
    )

    yield

def create_app() -> FastAPI:
    app = FastAPI(
        title="Architecture Diagram Validator API",
        description=(
            "Validates and benchmarks cloud architecture diagrams using "
            "multi-modal LLM analysis.\n\n"
            "**Part 1 — Extractor:** Upload a diagram → receive structured JSON "
            "of every component, connection, security posture, and ARB findings.\n\n"
            "**Part 2 — Evaluator:** Upload a diagram + baseline image → receive "
            "a scored evaluation report with APPROVED / CONDITIONAL / REJECTED decision."
        ),
        version="1.0.0",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.add_middleware(RequestIDMiddleware)
    app.add_middleware(TimingMiddleware)

    prefix = "/api/v1"
    app.include_router(extractor.router, prefix=prefix, tags=["1 · Extractor"])
    app.include_router(evaluator.router, prefix=prefix, tags=["2 · Evaluator"])
    app.include_router(jobs.router,      prefix=prefix, tags=["3 · Jobs"])

    register_exception_handlers(app)
    return app


app = create_app()