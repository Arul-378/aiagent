"""
Part 2 — Baseline evaluation service.

Key improvements over original:
  1. Pillar scores computed in Python (not by LLM) — eliminates arithmetic errors.
  2. APPROVED/CONDITIONAL/REJECTED decision computed in Python from the scores.
  3. Pillar list injected into prompt at call time — prompt and code always in sync.
  4. ensure_required_sections() ported and extended here.
  5. Runs in a background thread for the async job pattern.
"""
import logging
import uuid
from typing import Any

from app.core.config import settings
from app.core.exceptions import JSONParseError, LLMError
from app.prompts.evaluator_prompt import (
    EVALUATOR_SYSTEM_PROMPT,
    build_evaluator_prompt,
)
from app.services.image_validator import validate_upload
from app.services.llm_client import call_vision_llm
from app.services.output_writer import save_evaluation

logger = logging.getLogger(__name__)

# Single source of truth — injected into prompt at call time
REQUIRED_PILLARS = [
    "networking", "compute", "storage", "database", "security",
    "monitoring_logging", "reliability_ha", "performance",
    "cost_optimization", "compliance_governance", "maintainability",
]

# Penalty values per severity
_PENALTIES: dict[str, float] = {"HIGH": 15.0, "MEDIUM": 8.0, "LOW": 3.0}

# Decision thresholds
_APPROVED_THRESHOLD    = 85.0
_CONDITIONAL_THRESHOLD = 70.0


def _compute_pillar_scores(evaluation: dict) -> dict[str, dict]:
    """
    Compute pillar scores from the LLM's raw counts.
    Formula: score = (matched / required) * 100 - penalties
    Color:   >= 85 GREEN | 70-84 ORANGE | <70 RED

    The LLM emits pillar_raw_counts with matched/required/missing.
    We compute the numeric score here in Python — not in the LLM.
    """
    raw_counts = evaluation.get("pillar_raw_counts", {})
    critical_issues = evaluation.get("critical_issues", [])

    # Build a severity lookup per pillar from critical issues
    pillar_severity: dict[str, list[str]] = {p: [] for p in REQUIRED_PILLARS}
    for issue in critical_issues:
        if isinstance(issue, dict):
            pillar = issue.get("pillar", "")
            severity = issue.get("severity", "LOW")
            if pillar in pillar_severity:
                pillar_severity[pillar].append(severity)

    pillar_scores: dict[str, dict] = {}

    for pillar in REQUIRED_PILLARS:
        counts = raw_counts.get(pillar, {})
        matched  = int(counts.get("matched",  0))
        required = int(counts.get("required", 0))
        missing  = counts.get("missing", [])

        # Compute penalty from critical issues in this pillar
        penalties = sum(
            _PENALTIES.get(sev, 0.0)
            for sev in pillar_severity.get(pillar, [])
        )

        if required > 0:
            raw_score = (matched / required) * 100.0 - penalties
        else:
            # No required components for this pillar in this architecture
            raw_score = 100.0 if matched >= 0 else 0.0

        score = max(0.0, min(100.0, raw_score))

        if score >= 85:
            color = "GREEN"
        elif score >= 70:
            color = "ORANGE"
        else:
            color = "RED"

        pillar_scores[pillar] = {
            "score":    round(score, 1),
            "color":    color,
            "matched":  matched,
            "required": required,
            "missing":  missing,
            "penalties": round(penalties, 1),
        }

    return pillar_scores


def _compute_overall_score(pillar_scores: dict[str, dict]) -> float:
    """Weighted average across all pillars. Equal weight for now."""
    if not pillar_scores:
        return 0.0
    total = sum(v.get("score", 0.0) for v in pillar_scores.values())
    return round(total / len(pillar_scores), 1)


def _compute_decision(
    overall_score: float,
    pillar_scores: dict[str, dict],
    critical_issues: list,
) -> tuple[str, str, str]:
    """
    Deterministic decision logic — mirrors the original prompt rules but
    implemented in Python so it cannot hallucinate.

    Returns: (decision, color, decision_reason)
    """
    high_critical = sum(
        1 for issue in critical_issues
        if isinstance(issue, dict) and issue.get("severity") == "HIGH"
    )

    security_score  = pillar_scores.get("security",           {}).get("score", 0.0)
    monitoring_score = pillar_scores.get("monitoring_logging", {}).get("score", 0.0)
    reliability_score = pillar_scores.get("reliability_ha",   {}).get("score", 0.0)

    # REJECTED conditions
    if overall_score < _CONDITIONAL_THRESHOLD:
        return (
            "REJECTED", "RED",
            f"Overall score {overall_score:.1f} is below the minimum threshold of "
            f"{_CONDITIONAL_THRESHOLD}.",
        )

    core_critical_missing = any(
        isinstance(i, dict)
        and i.get("severity") == "HIGH"
        and i.get("standard_type", "") in {
            "identity_access", "authentication_authorization",
            "logging", "metrics", "tracing",
        }
        for i in critical_issues
    )
    if core_critical_missing:
        return (
            "REJECTED", "RED",
            "Core critical components (identity, logging, or metrics) are missing.",
        )

    # APPROVED conditions
    if (
        overall_score >= _APPROVED_THRESHOLD
        and high_critical == 0
        and security_score  >= 80.0
        and monitoring_score >= 80.0
        and reliability_score >= 80.0
    ):
        return (
            "APPROVED", "GREEN",
            f"Overall score {overall_score:.1f} meets threshold. "
            "All core pillars pass.",
        )

    # CONDITIONAL
    return (
        "CONDITIONAL", "ORANGE",
        f"Overall score {overall_score:.1f} is above the conditional threshold "
        f"but has {high_critical} high-severity gap(s) or pillar scores below 80.",
    )


def _ensure_required_sections(result: dict) -> dict:
    """
    Guarantee every expected key exists with safe defaults.
    Normalises legacy key names (baseline -> baseline_json, source -> source_json).
    Computes pillar scores and decision in Python.
    """
    if not isinstance(result, dict):
        raise JSONParseError(
            f"LLM result must be a JSON object, got {type(result).__name__}"
        )

    # Normalise legacy key names
    result["baseline_json"] = result.pop("baseline", None) or result.get("baseline_json") or {}
    result["source_json"]   = result.pop("source",   None) or result.get("source_json")   or {}

    result.setdefault("evaluation",         {})
    result.setdefault("evaluation_summary", {})
    result.setdefault("ui_dashboard",       {})

    for section, key in [
        ("baseline_json", "components"), ("baseline_json", "relationships"),
        ("source_json",   "components"), ("source_json",   "relationships"),
    ]:
        result[section].setdefault(key, [])
    for k in ("provider", "architecture_type"):
        result["baseline_json"].setdefault(k, "")
        result["source_json"].setdefault(k, "")

    ev = result["evaluation"]
    for key in ("normalized_baseline", "normalized_source", "matched", "missing",
                "extra", "critical_issues", "recommendations", "improvement_actions"):
        ev.setdefault(key, [])

    # Compute pillar scores in Python from LLM's raw counts
    pillar_scores = _compute_pillar_scores(ev)
    ev["pillar_scores"] = pillar_scores

    overall_score = _compute_overall_score(pillar_scores)
    decision, color, decision_reason = _compute_decision(
        overall_score, pillar_scores, ev.get("critical_issues", [])
    )

    ev["overall_score"] = overall_score
    ev["decision"]      = decision
    ev["color"]         = color

    # Populate evaluation_summary
    sm = result["evaluation_summary"]
    sm.setdefault("provider",                   result["baseline_json"].get("provider", ""))
    sm.setdefault("architecture_type",          result["baseline_json"].get("architecture_type", ""))
    sm["overall_score"]   = overall_score
    sm["decision"]        = decision
    sm["color"]           = color
    sm["decision_reason"] = decision_reason
    sm.setdefault("approval_condition",         "")
    sm.setdefault("rejection_reason",           "")
    sm.setdefault("source_architecture_status", "")
    sm.setdefault("strengths",                  [])
    sm.setdefault("weak_areas",                 [])
    sm.setdefault("critical_issues",            ev.get("critical_issues", []))
    sm.setdefault("improvement_plan",           ev.get("improvement_actions", []))

    # Populate ui_dashboard
    ui = result["ui_dashboard"]
    ui["overall"] = {"score": overall_score, "decision": decision, "color": color}

    existing_pillars = {
        card.get("pillar")
        for card in ui.get("pillar_cards", [])
        if isinstance(card, dict)
    }
    ui.setdefault("pillar_cards", [])
    for pillar in REQUIRED_PILLARS:
        if pillar not in existing_pillars:
            pd = pillar_scores.get(pillar, {})
            ui["pillar_cards"].append({
                "pillar":   pillar,
                "score":    pd.get("score",    0),
                "color":    pd.get("color",    "RED"),
                "matched":  pd.get("matched",  0),
                "required": pd.get("required", 0),
                "missing":  pd.get("missing",  []),
            })

    ui.setdefault("critical_issues",        ev.get("critical_issues", []))
    ui.setdefault("recommendations",        ev.get("recommendations", []))
    ui.setdefault("improvement_actions",    ev.get("improvement_actions", []))
    ui.setdefault("score_improvement_plan", sm.get("improvement_plan", []))

    return result


def run_evaluation(
    source_json: dict,
    baseline_bytes: bytes,
    baseline_filename: str,
    baseline_content_type: str,
) -> tuple[dict[str, Any], str, list[str]]:
    """
    Full evaluation pipeline.

    Args:
        source_json:            Part 1 extraction result as a dict.
        baseline_bytes:         Raw baseline image bytes.
        baseline_filename:      Original filename.
        baseline_content_type:  MIME type.

    Returns:
        (result_dict, run_id, output_file_paths)
    """
    run_id = str(uuid.uuid4())
    logger.info(
        "run_id=%s Starting evaluation: baseline=%s size=%d bytes",
        run_id, baseline_filename, len(baseline_bytes),
    )

    # Validate baseline image
    image_info = validate_upload(
        baseline_filename, baseline_content_type, baseline_bytes
    )
    logger.info(
        "run_id=%s Baseline image validated: %dx%d px",
        run_id, image_info.width, image_info.height,
    )

    # Build prompt with pillar list injected
    user_prompt = build_evaluator_prompt(source_json, REQUIRED_PILLARS)
    logger.info("run_id=%s Prompt built: %d chars", run_id, len(user_prompt))

    # LLM call
    raw = call_vision_llm(
        system_prompt=EVALUATOR_SYSTEM_PROMPT,
        user_prompt=user_prompt,
        image_bytes=baseline_bytes,
        mime_type=image_info.mime_type,
    )

    # Parse
    import json as _json, re as _re
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = "\n".join(
            line for line in cleaned.splitlines()
            if not line.strip().startswith("```")
        ).strip()
    try:
        result = _json.loads(cleaned)
    except _json.JSONDecodeError:
        start = cleaned.find("{")
        end   = cleaned.rfind("}")
        if start != -1 and end != -1:
            try:
                result = _json.loads(cleaned[start:end + 1])
            except _json.JSONDecodeError as exc:
                logger.error("JSON parse failed. Full raw output:\n%s", raw)
                raise JSONParseError(f"LLM returned non-parseable JSON: {exc}") from exc
        else:
            raise JSONParseError("No JSON object found in LLM response.")

    # Enrich, compute scores, compute decision
    result = _ensure_required_sections(result)

    # Save all 5 output files locally
    output_files = save_evaluation(run_id, result)

    logger.info(
        "run_id=%s Evaluation complete: score=%.1f decision=%s",
        run_id,
        result["evaluation_summary"]["overall_score"],
        result["evaluation_summary"]["decision"],
    )

    return result, run_id, output_files