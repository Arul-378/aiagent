"""
Local file output writer.

All JSON outputs are stored under OUTPUT_DIR (from config).
Each run gets its own subdirectory named by run_id — no silent overwrites.

Directory layout per run:
  output/
    {run_id}/
      extraction.json          ← Part 1 result
      arb_findings.md          ← ARB markdown table
    evaluation_{run_id}/
      baseline.json
      source.json
      evaluation.json
      ui_dashboard.json
      full_result.json
"""
import json
import logging
from pathlib import Path
from typing import Any

from app.core.config import settings

logger = logging.getLogger(__name__)


def ensure_output_dir() -> None:
    """Called once at startup to guarantee the output root exists."""
    Path(settings.OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    logger.info("Output directory ready: %s", settings.OUTPUT_DIR)


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    logger.info("Saved → %s", path)


def _write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    logger.info("Saved → %s", path)


def save_extraction(run_id: str, result: dict) -> list[str]:
    """
    Save Part 1 extraction output.
    Returns list of absolute file paths written.
    """
    base = Path(settings.OUTPUT_DIR) / run_id
    files = []

    extraction_path = base / "extraction.json"
    _write_json(extraction_path, result)
    files.append(str(extraction_path))

    # ARB markdown table — mirrors original export_arb_table_markdown()
    # but saved to the correct run directory instead of cwd
    findings = result.get("arbFindings", [])
    if findings:
        arch = result.get("architecture", {})
        md_lines = [
            "# Architecture Review Board Findings\n",
            f"**Architecture:** {arch.get('name', 'Unknown')}\n\n",
            f"**Description:** {arch.get('description', 'N/A')}\n\n",
            "## Key Findings\n\n",
            "| ID | Observation | Recommendation | Priority |\n",
            "|---|---|---|---|\n",
        ]
        for f in findings:
            obs = str(f.get("observation", "N/A")).replace("|", r"\|")
            rec = str(f.get("recommendation", "N/A")).replace("|", r"\|")
            md_lines.append(
                f"| {f.get('id', 'N/A')} | {obs} | {rec} | {f.get('priority', 'N/A')} |\n"
            )
        arb_path = base / "arb_findings.md"
        _write_text(arb_path, "".join(md_lines))
        files.append(str(arb_path))

    return files


def save_evaluation(run_id: str, result: dict) -> list[str]:
    """
    Save Part 2 evaluation output — 5 files mirroring original save_outputs().
    Returns list of absolute file paths written.
    """
    base = Path(settings.OUTPUT_DIR) / f"evaluation_{run_id}"
    files = []

    file_map = {
        "baseline.json":   result.get("baseline_json",   {}),
        "source.json":     result.get("source_json",     {}),
        "evaluation.json": result.get("evaluation",      {}),
        "ui_dashboard.json": result.get("ui_dashboard",  {}),
        "full_result.json":  result,
    }

    for name, data in file_map.items():
        path = base / name
        _write_json(path, data)
        files.append(str(path))

    return files