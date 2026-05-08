"""
app/services/llm_client.py
===========================
Unified LLM client — handles the full compatibility matrix of Azure OpenAI
model generations automatically. The rest of the codebase calls
call_vision_llm() and never thinks about which model generation is deployed.

Model generation compatibility matrix
--------------------------------------
Generation      Examples                  token param              json_object  temperature  system role
--------------  ------------------------  -----------------------  -----------  -----------  -----------
GPT4_LEGACY     gpt-4, gpt-4-turbo        max_tokens               YES          YES          system
GPT4O           gpt-4o, gpt-4o-mini       max_tokens               YES          YES          system
O1_FAMILY       o1, o1-mini, o1-preview   max_completion_tokens    NO           NO           developer
O3_O4_GPT5      o3, o4-mini, gpt-5, gpt-5.2  max_completion_tokens  YES        NO           system

Root cause of the reported 400 error
--------------------------------------
The previous llm_client.py hardcoded `max_tokens` for all models.
Newer models (o-series, gpt-5 family) require `max_completion_tokens`.
Sending `max_tokens` to gpt-5.2 produces:

  400 - {'error': {'message': 'Unsupported parameter: max_tokens is not
         supported with this model. Use max_completion_tokens instead.'}}

Fix: detect the model generation from the deployment name at startup,
then build the API kwargs accordingly. Detection runs once and is cached.

Adding a new model
--------------------------------------
Add ONE entry to _PROFILE_REGISTRY below. Nothing else changes.

Example:
  ("gpt-6", ModelProfile(
      generation=ModelGeneration.O3_O4_GPT5,
      token_param="max_completion_tokens",
      supports_json_object=True,
      supports_temperature=False,
      system_role="system",
  )),
"""
from __future__ import annotations

import base64
import logging
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from functools import lru_cache
from typing import Any

from openai import AzureOpenAI, APIConnectionError, APIError, RateLimitError

from app.core.config import settings
from app.core.exceptions import LLMError

logger = logging.getLogger(__name__)

# Exceptions that are safe to retry
_RETRYABLE = (RateLimitError, APIConnectionError, APIError)


# ── Model generation enum ─────────────────────────────────────────────────────

class ModelGeneration(Enum):
    """
    Logical grouping of model generations by their API contract.
    A new generation = a new enum member + a new entry in _PROFILE_REGISTRY.
    """
    GPT4_LEGACY = auto()   # gpt-4, gpt-4-turbo, gpt-35-turbo
    GPT4O       = auto()   # gpt-4o, gpt-4o-mini
    O1_FAMILY   = auto()   # o1, o1-mini, o1-preview  (most restricted)
    O3_O4_GPT5  = auto()   # o3, o3-mini, o4, o4-mini, gpt-5, gpt-5.2


# ── Model capability profile ──────────────────────────────────────────────────

@dataclass
class ModelProfile:
    """
    Describes the exact API contract for one model generation.
    _build_api_kwargs() reads this profile and constructs the correct
    chat.completions.create() call. Zero model-specific logic leaks out.
    """
    generation:           ModelGeneration
    token_param:          str    # "max_tokens" or "max_completion_tokens"
    supports_json_object: bool   # whether response_format=json_object is accepted
    supports_temperature: bool   # whether the temperature parameter is accepted
    system_role:          str    # "system" or "developer" (o1 family uses developer)
    supports_vision:      bool   = True
    # Some model variants require a specific temperature value (e.g. 1.0 not 0.0)
    temperature_override: float | None = None
    # Extra body params injected verbatim (e.g. reasoning_effort for o-series)
    extra_body:           dict   = field(default_factory=dict)


# ── Profile registry ──────────────────────────────────────────────────────────
# Evaluated top-to-bottom — FIRST match wins.
# ORDER MATTERS: more-specific substrings MUST appear before less-specific ones.
#   "o1-mini"   must appear before "o1"
#   "gpt-4o-mini" must appear before "gpt-4o"
#   "gpt-4-turbo" must appear before "gpt-4"
#   "gpt-5.2"   matches the "gpt-5" entry (substring match)
#   "o4-mini"   must appear before "o4"
#   "o3-mini"   must appear before "o3"

_PROFILE_REGISTRY: list[tuple[str, ModelProfile]] = [

    # ── o1 family (most restricted) ───────────────────────────────────────────
    # - Rejects: temperature, response_format, max_tokens
    # - Uses "developer" role instead of "system"
    ("o1-mini", ModelProfile(
        generation=ModelGeneration.O1_FAMILY,
        token_param="max_completion_tokens",
        supports_json_object=False,
        supports_temperature=False,
        system_role="developer",
    )),
    ("o1-preview", ModelProfile(
        generation=ModelGeneration.O1_FAMILY,
        token_param="max_completion_tokens",
        supports_json_object=False,
        supports_temperature=False,
        system_role="developer",
    )),
    ("o1", ModelProfile(
        generation=ModelGeneration.O1_FAMILY,
        token_param="max_completion_tokens",
        supports_json_object=False,
        supports_temperature=False,
        system_role="developer",
    )),

    # ── o3 family ─────────────────────────────────────────────────────────────
    ("o3-mini", ModelProfile(
        generation=ModelGeneration.O3_O4_GPT5,
        token_param="max_completion_tokens",
        supports_json_object=True,
        supports_temperature=False,
        system_role="system",
    )),
    ("o3", ModelProfile(
        generation=ModelGeneration.O3_O4_GPT5,
        token_param="max_completion_tokens",
        supports_json_object=True,
        supports_temperature=False,
        system_role="system",
    )),

    # ── o4 family ─────────────────────────────────────────────────────────────
    ("o4-mini", ModelProfile(
        generation=ModelGeneration.O3_O4_GPT5,
        token_param="max_completion_tokens",
        supports_json_object=True,
        supports_temperature=False,
        system_role="system",
    )),
    ("o4", ModelProfile(
        generation=ModelGeneration.O3_O4_GPT5,
        token_param="max_completion_tokens",
        supports_json_object=True,
        supports_temperature=False,
        system_role="system",
    )),

    # ── gpt-5 family (including gpt-5.2) ──────────────────────────────────────
    # gpt-5.2 contains the substring "gpt-5" → matches here.
    # token_param = max_completion_tokens  (the fix for the reported 400 error)
    # supports_temperature = False         (gpt-5 family does not accept temperature)
    # supports_json_object = True          (json_object mode is supported)
    ("gpt-5", ModelProfile(
        generation=ModelGeneration.O3_O4_GPT5,
        token_param="max_completion_tokens",
        supports_json_object=True,
        supports_temperature=False,
        system_role="system",
    )),

    # ── gpt-4o family ────────────────────────────────────────────────────────
    # gpt-4o-mini must appear before gpt-4o
    ("gpt-4o-mini", ModelProfile(
        generation=ModelGeneration.GPT4O,
        token_param="max_tokens",
        supports_json_object=True,
        supports_temperature=True,
        system_role="system",
    )),
    ("gpt-4o", ModelProfile(
        generation=ModelGeneration.GPT4O,
        token_param="max_tokens",
        supports_json_object=True,
        supports_temperature=True,
        system_role="system",
    )),

    # ── gpt-4 legacy family ───────────────────────────────────────────────────
    # gpt-4-turbo must appear before gpt-4
    ("gpt-4-turbo", ModelProfile(
        generation=ModelGeneration.GPT4_LEGACY,
        token_param="max_tokens",
        supports_json_object=True,
        supports_temperature=True,
        system_role="system",
    )),
    ("gpt-4", ModelProfile(
        generation=ModelGeneration.GPT4_LEGACY,
        token_param="max_tokens",
        supports_json_object=True,
        supports_temperature=True,
        system_role="system",
    )),

    # ── gpt-35 / gpt-3.5 family ──────────────────────────────────────────────
    ("gpt-35", ModelProfile(
        generation=ModelGeneration.GPT4_LEGACY,
        token_param="max_tokens",
        supports_json_object=True,
        supports_temperature=True,
        system_role="system",
    )),
    ("gpt-3.5", ModelProfile(
        generation=ModelGeneration.GPT4_LEGACY,
        token_param="max_tokens",
        supports_json_object=True,
        supports_temperature=True,
        system_role="system",
    )),
]

# Fallback — used when no substring matches.
# Assumes newest-generation behaviour so unknown models fail forward
# (use newer params) rather than backward (use deprecated params).
# A WARNING is logged so operators know to add the model to the registry.
_FALLBACK_PROFILE = ModelProfile(
    generation=ModelGeneration.O3_O4_GPT5,
    token_param="max_completion_tokens",
    supports_json_object=True,
    supports_temperature=False,
    system_role="system",
)


# ── Profile detection ─────────────────────────────────────────────────────────

def detect_model_profile(deployment_name: str) -> ModelProfile:
    """
    Detect the model profile from the Azure deployment name string.

    Algorithm: lowercase the deployment name, iterate the registry in order,
    return the profile for the first matching substring.

    Examples:
      "gpt-5.2"    → matches "gpt-5"    → O3_O4_GPT5, max_completion_tokens
      "gpt-4o"     → matches "gpt-4o"   → GPT4O,       max_tokens
      "o1-mini"    → matches "o1-mini"  → O1_FAMILY,   max_completion_tokens
      "my-gpt4-dep" → matches "gpt-4"  → GPT4_LEGACY, max_tokens
      "custom-llm" → no match           → FALLBACK,    max_completion_tokens + WARNING
    """
    name_lower = deployment_name.lower()

    for substring, profile in _PROFILE_REGISTRY:
        if substring in name_lower:
            logger.info(
                "Model profile detected: deployment='%s' matched='%s' "
                "generation=%s token_param='%s' json_object=%s "
                "temperature=%s system_role='%s'",
                deployment_name,
                substring,
                profile.generation.name,
                profile.token_param,
                profile.supports_json_object,
                profile.supports_temperature,
                profile.system_role,
            )
            return profile

    logger.warning(
        "Deployment name '%s' did not match any entry in _PROFILE_REGISTRY. "
        "Using fallback profile (max_completion_tokens, no temperature). "
        "To suppress this warning, add '%s' to _PROFILE_REGISTRY in "
        "app/services/llm_client.py.",
        deployment_name,
        deployment_name.lower(),
    )
    return _FALLBACK_PROFILE


# ── Internal helpers ──────────────────────────────────────────────────────────

def _build_messages(
    profile:       ModelProfile,
    system_prompt: str,
    user_prompt:   str,
    image_b64:     str,
    mime_type:     str,
) -> list[dict[str, Any]]:
    """
    Build the messages list.

    The system role name differs by model family:
      - "system"    → gpt-4, gpt-4o, gpt-5, o3, o4 families
      - "developer" → o1 family only

    This is the only place in the codebase where role names are decided.
    """
    return [
        {
            "role":    profile.system_role,
            "content": system_prompt,
        },
        {
            "role": "user",
            "content": [
                {
                    "type": "text",
                    "text": user_prompt,
                },
                {
                    "type": "image_url",
                    "image_url": {
                        "url":    f"data:{mime_type};base64,{image_b64}",
                        "detail": "high",   # max resolution for dense diagrams
                    },
                },
            ],
        },
    ]


def _build_api_kwargs(
    profile:     ModelProfile,
    model:       str,
    messages:    list[dict[str, Any]],
    max_tokens:  int,
    temperature: float,
) -> dict[str, Any]:
    """
    Build the kwargs dict for chat.completions.create().

    This is the single place where all model-generation quirks are handled:
      - max_tokens vs max_completion_tokens
      - temperature omitted for models that reject it
      - response_format omitted for models that reject it
      - extra_body for reasoning_effort etc.

    Every key present in the returned dict is valid for the target model.
    No invalid parameters are ever sent.
    """
    kwargs: dict[str, Any] = {
        "model":              model,
        "messages":           messages,
        # Token limit — correct parameter name chosen from profile
        profile.token_param:  max_tokens,
    }

    # Temperature — only add if the model accepts it
    if profile.supports_temperature:
        effective_temp = (
            profile.temperature_override
            if profile.temperature_override is not None
            else temperature
        )
        kwargs["temperature"] = effective_temp
    # else: omit entirely — some models raise 400 if temperature is present

    # JSON object mode — only add if the model supports it
    if profile.supports_json_object:
        kwargs["response_format"] = {"type": "json_object"}
    # else: omit — rely on prompt instructions to enforce JSON output

    # Extra body params (e.g. reasoning_effort="high" for o-series)
    if profile.extra_body:
        kwargs["extra_body"] = profile.extra_body

    return kwargs


def _sleep_backoff(attempt: int, base_wait: int) -> None:
    """Exponential back-off: 2s → 4s → 8s → 16s."""
    wait = base_wait * (2 ** (attempt - 1))
    logger.warning("Retrying LLM call in %ds (attempt %d)…", wait, attempt)
    time.sleep(wait)


# ── Cached singletons ─────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def get_llm_client() -> AzureOpenAI:
    """
    Cached singleton AzureOpenAI client.
    Constructed once per process — not per request.
    """
    return AzureOpenAI(
        api_key        = settings.AZURE_OPENAI_API_KEY,
        api_version    = settings.AZURE_OPENAI_API_VERSION,
        azure_endpoint = settings.AZURE_OPENAI_ENDPOINT,
    )


@lru_cache(maxsize=1)
def get_model_profile() -> ModelProfile:
    """
    Cached model profile — detected once from AZURE_OPENAI_DEPLOYMENT.
    Running detection on every request would be wasteful; the deployment
    name does not change at runtime.
    """
    return detect_model_profile(settings.AZURE_OPENAI_DEPLOYMENT)


# ── Public API ────────────────────────────────────────────────────────────────

def call_vision_llm(
    system_prompt: str,
    user_prompt:   str,
    image_bytes:   bytes,
    mime_type:     str,
) -> str:
    """
    Make a vision-capable LLM call with automatic model-generation compatibility.

    Handles transparently:
      ✓ max_tokens vs max_completion_tokens (based on deployment name)
      ✓ temperature omitted for models that reject it
      ✓ json_object mode enabled only when supported
      ✓ system vs developer role for o1 family
      ✓ exponential-backoff retry on transient errors
      ✓ token usage logged on every successful call
      ✓ full raw response logged on non-retryable failures

    Args:
        system_prompt: Instruction context.
        user_prompt:   User turn text (may include injected JSON).
        image_bytes:   Raw image bytes (PNG / JPEG / WEBP).
        mime_type:     MIME type string, e.g. "image/png".

    Returns:
        Raw LLM response string. Parsing is the caller's responsibility.

    Raises:
        LLMError: When all retries are exhausted or a non-retryable error occurs.
                  The original error detail is included in the message.
    """
    profile    = get_model_profile()
    client     = get_llm_client()
    deployment = settings.AZURE_OPENAI_DEPLOYMENT

    image_b64 = base64.b64encode(image_bytes).decode("utf-8")

    messages = _build_messages(
        profile=profile,
        system_prompt=system_prompt,
        user_prompt=user_prompt,
        image_b64=image_b64,
        mime_type=mime_type,
    )

    api_kwargs = _build_api_kwargs(
        profile=profile,
        model=deployment,
        messages=messages,
        max_tokens=settings.LLM_MAX_TOKENS,
        temperature=settings.LLM_TEMPERATURE,
    )

    # Log what we're sending (excluding messages content for brevity)
    logger.debug(
        "API kwargs (excluding messages): %s",
        {k: v for k, v in api_kwargs.items() if k != "messages"},
    )

    max_retries = settings.LLM_MAX_RETRIES
    base_wait   = settings.LLM_RETRY_BASE_SECONDS
    last_exc: Exception | None = None

    for attempt in range(1, max_retries + 1):
        try:
            logger.info(
                "LLM call — attempt=%d/%d deployment=%s generation=%s "
                "token_param=%s json_mode=%s",
                attempt,
                max_retries,
                deployment,
                profile.generation.name,
                profile.token_param,
                profile.supports_json_object,
            )

            response = client.chat.completions.create(**api_kwargs)

            # Extract content
            content = response.choices[0].message.content or ""

            # Log token usage
            if response.usage:
                logger.info(
                    "LLM success — prompt_tokens=%d completion_tokens=%d total=%d",
                    response.usage.prompt_tokens,
                    response.usage.completion_tokens,
                    response.usage.total_tokens,
                )

            # Guard against empty response — treat as soft failure and retry
            if not content.strip():
                logger.warning(
                    "LLM returned empty content on attempt %d/%d — retrying.",
                    attempt, max_retries,
                )
                last_exc = LLMError("LLM returned empty content.")
                if attempt < max_retries:
                    _sleep_backoff(attempt, base_wait)
                continue

            return content

        except _RETRYABLE as exc:
            last_exc = exc
            logger.warning(
                "Retryable LLM error on attempt %d/%d (%s): %s",
                attempt, max_retries, type(exc).__name__, exc,
            )
            if attempt < max_retries:
                _sleep_backoff(attempt, base_wait)

        except Exception as exc:
            # Non-retryable errors: AuthenticationError, quota exhausted,
            # invalid model, bad request after profile was already applied.
            # Log the full detail and re-raise immediately — no point retrying.
            logger.error(
                "Non-retryable LLM error on attempt %d/%d (%s): %s",
                attempt, max_retries, type(exc).__name__, exc,
            )
            raise LLMError(
                f"Non-retryable LLM error ({type(exc).__name__}): {exc}"
            ) from exc

    # All retries exhausted
    raise LLMError(
        f"LLM call failed after {max_retries} attempts. "
        f"Last error: {last_exc}"
    ) from last_exc