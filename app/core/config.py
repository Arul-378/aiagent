"""
app/core/config.py
==================
Central settings — single source of truth for all configuration.

Root cause of the PydanticUserError that was reported:
  The previous version had hardcoded values assigned directly inside the
  Settings class body WITHOUT type annotations, e.g.:

      AZURE_OPENAI_API_KEY = 'your-api-key-here'  # ← WRONG: no annotation
      AZURE_OPENAI_DEPLOYMENT = 'gpt-5.2'         # ← WRONG: no annotation

  Pydantic v2 requires every field to have an explicit type annotation.
  An un-annotated assignment is treated as a plain class attribute and
  raises PydanticUserError at import time.

Fix applied — every field is declared with its type:
      AZURE_OPENAI_API_KEY: str                 # ← CORRECT: annotated field
      AZURE_OPENAI_DEPLOYMENT: str = 'gpt-5.2' # ← CORRECT: annotated + default

Security fix applied — NO secrets in source code.
  All values are read from the .env file (or real environment variables).
  Copy .env.example → .env, fill in real values, never commit .env to git.

Pydantic v2 computed_field used for derived properties (MAX_UPLOAD_BYTES,
OUTPUT_PATH) so they are visible in model_dump() and schema export.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import computed_field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """
    Application settings loaded from environment variables / .env file.

    Field declaration rules (Pydantic v2):
      - Fields with NO default  → required (app refuses to start if missing)
      - Fields WITH a default   → optional (env var overrides the default)
      - Properties              → declared with @computed_field + @property

    All field names must have a type annotation. This is the fix for the
    reported PydanticUserError.
    """

    model_config = SettingsConfigDict(
        env_file=".env",           # load from .env in the working directory
        env_file_encoding="utf-8",
        case_sensitive=False,      # AZURE_OPENAI_API_KEY == azure_openai_api_key
        extra="ignore",            # silently ignore unknown env vars (e.g. from OS)
    )

    # ── Azure OpenAI — ALL REQUIRED (no defaults) ─────────────────────────────
    # These have no default value → Pydantic raises ValidationError at startup
    # if they are missing from .env or the environment.
    # This is intentional: fail fast rather than fail on first API call.
    AZURE_OPENAI_API_KEY:     str   # required — no default
    AZURE_OPENAI_ENDPOINT:    str   # required — no default

    # These have defaults that match your current deployment.
    # Override in .env if needed.
    AZURE_OPENAI_API_VERSION: str   = "2024-12-01-preview"
    AZURE_OPENAI_DEPLOYMENT:  str   = "gpt-5.2"

    # ── Local output ──────────────────────────────────────────────────────────
    # All JSON files and markdown reports are saved here.
    # Each run creates its own subdirectory: output/{run_id}/
    OUTPUT_DIR: str = "./output"

    # ── Upload guardrails ─────────────────────────────────────────────────────
    MAX_UPLOAD_MB: int = 20

    # ── LLM tunables ─────────────────────────────────────────────────────────
    # IMPORTANT: Do NOT rename LLM_MAX_TOKENS to LLM_MAX_COMPLETION_TOKENS.
    # The correct API parameter name (max_tokens vs max_completion_tokens) is
    # chosen automatically at call time in llm_client.py based on the
    # deployment name. The value here is model-agnostic.
    LLM_MAX_TOKENS:         int   = 16000
    LLM_MAX_RETRIES:        int   = 4
    LLM_RETRY_BASE_SECONDS: int   = 2

    # Temperature — set to 0.0 for deterministic, reproducible extractions.
    # Note: models that do not support temperature (o1, o3, o4, gpt-5 family)
    # will have this parameter omitted automatically in llm_client.py.
    LLM_TEMPERATURE:        float = 0.0

    # ── Computed / derived properties ─────────────────────────────────────────
    # @computed_field is the Pydantic v2 way to expose derived values.
    # Do NOT use @property alone — it is invisible to model_dump() and
    # schema generation without @computed_field.

    @computed_field
    @property
    def MAX_UPLOAD_BYTES(self) -> int:
        """File size limit in bytes (derived from MAX_UPLOAD_MB)."""
        return self.MAX_UPLOAD_MB * 1024 * 1024

    @computed_field
    @property
    def OUTPUT_PATH(self) -> Path:
        """Output directory as a Path object."""
        return Path(self.OUTPUT_DIR)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Return the cached Settings singleton.

    lru_cache ensures Settings() is constructed exactly once per process.
    This means .env is read once at startup, not on every request.

    The cache is intentionally not invalidated at runtime — config changes
    require a process restart, which is the correct behaviour for a
    production service.
    """
    return Settings()


# Module-level singleton — import this everywhere instead of calling
# get_settings() directly. Both are equivalent but `settings.X` reads better.
settings: Settings = get_settings()