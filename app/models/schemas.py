"""
Pydantic schemas — the single source of truth for all request/response shapes.

Design decisions:
  - Separate Input schemas (what the API accepts) from Output schemas (what it returns).
  - Output schemas mirror the LLM JSON structure so validation catches LLM drift early.
  - All fields that the LLM might omit have safe defaults to prevent 500s.
"""
from __future__ import annotations

import uuid
from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


# ── Shared enums ──────────────────────────────────────────────────────────────

class JobStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    DONE    = "done"
    FAILED  = "failed"


class Decision(str, Enum):
    APPROVED    = "APPROVED"
    CONDITIONAL = "CONDITIONAL"
    REJECTED    = "REJECTED"


class DecisionColor(str, Enum):
    GREEN  = "GREEN"
    ORANGE = "ORANGE"
    RED    = "RED"


class Priority(str, Enum):
    CRITICAL      = "Critical"
    HIGH          = "High Priority"
    RECOMMENDED   = "Recommended"
    NICE_TO_HAVE  = "Nice to Have"


# ── Part 1 — Extractor output schema ─────────────────────────────────────────

class ComponentExposure(BaseModel):
    isInsideNetworkBoundary:    bool        = False
    boundaryName:               Optional[str] = None
    publicExposureStatus:       str         = "not determinable"
    publicExposureReason:       str         = ""
    privateConnectivityStatus:  str         = "not_visible"
    privateConnectivityReason:  str         = ""


class ArchComponent(BaseModel):
    id:                  str
    name:                str
    type:                str                 = ""
    category:            str                 = ""
    provider:            str                 = "Generic"
    spatialPosition:     str                 = ""
    labelReadConfidence: str                 = "medium"
    exposure:            ComponentExposure   = Field(default_factory=ComponentExposure)
    notes:               str                 = ""


class Connection(BaseModel):
    id:               str
    source:           str
    target:           str
    direction:        str  = "Unidirectional"
    protocol:         str  = "Unknown"
    encryptionStatus: str  = "not_visible"
    label:            Optional[str] = None


class ARBFinding(BaseModel):
    id:               str
    observation:      str
    recommendation:   str
    priority:         str
    category:         str                = ""
    linkedComponentIds: List[str]        = Field(default_factory=list)


class ScanSummary(BaseModel):
    totalLabelsRead:   int  = 0
    totalIconsObserved: int = 0
    scanOrder:         str  = ""
    quadrantsCovered:  List[str] = Field(default_factory=list)


class ExtractionResult(BaseModel):
    """Full output of Part 1 — extractor agent."""
    status:       str           = "success"
    scanSummary:  ScanSummary   = Field(default_factory=ScanSummary)
    metadata:     Dict[str, Any] = Field(default_factory=dict)
    architecture: Dict[str, Any] = Field(default_factory=dict)
    components:   List[ArchComponent]   = Field(default_factory=list)
    connections:  List[Connection]      = Field(default_factory=list)
    boundaries:   Dict[str, Any]        = Field(default_factory=dict)
    security:     Dict[str, Any]        = Field(default_factory=dict)
    aiMlSpecific: Dict[str, Any]        = Field(default_factory=dict)
    operations:   Dict[str, Any]        = Field(default_factory=dict)
    techStack:    Dict[str, Any]        = Field(default_factory=dict)
    arbFindings:  List[ARBFinding]      = Field(default_factory=list)

    # Internal — not serialised to client
    _run_id:      str = Field(default_factory=lambda: str(uuid.uuid4()), exclude=True)


# ── Part 2 — Evaluator output schema ─────────────────────────────────────────

class PillarScore(BaseModel):
    score:    float      = 0.0
    color:    str        = "RED"
    matched:  int        = 0
    required: int        = 0
    missing:  List[str]  = Field(default_factory=list)
    penalties: float     = 0.0


class ImprovementAction(BaseModel):
    action_id:            str
    priority:             str
    pillar:               str
    finding:              str
    recommended_action:   str
    component_to_add:     str        = ""
    where_to_add:         str        = ""
    why_required:         str        = ""
    expected_score_gain:  float      = 0.0
    implementation_notes: str        = ""
    approval_impact:      str        = ""


class EvaluationSummary(BaseModel):
    provider:                  str           = ""
    architecture_type:         str           = ""
    overall_score:             float         = 0.0
    decision:                  str           = ""
    color:                     str           = ""
    decision_reason:           str           = ""
    approval_condition:        str           = ""
    rejection_reason:          str           = ""
    source_architecture_status: str          = ""
    strengths:                 List[str]     = Field(default_factory=list)
    weak_areas:                List[str]     = Field(default_factory=list)
    critical_issues:           List[Any]     = Field(default_factory=list)
    improvement_plan:          List[Any]     = Field(default_factory=list)


class EvaluationResult(BaseModel):
    """Full output of Part 2 — evaluator agent."""
    baseline_json:      Dict[str, Any]       = Field(default_factory=dict)
    source_json:        Dict[str, Any]       = Field(default_factory=dict)
    evaluation:         Dict[str, Any]       = Field(default_factory=dict)
    evaluation_summary: EvaluationSummary    = Field(default_factory=EvaluationSummary)
    ui_dashboard:       Dict[str, Any]       = Field(default_factory=dict)


# ── Job tracking ──────────────────────────────────────────────────────────────

class JobRecord(BaseModel):
    job_id:     str
    status:     JobStatus = JobStatus.PENDING
    result:     Optional[Dict[str, Any]] = None
    error:      Optional[str]            = None
    created_at: float = 0.0
    updated_at: float = 0.0
    output_files: List[str]              = Field(default_factory=list)


# ── API response wrappers ─────────────────────────────────────────────────────

class ExtractResponse(BaseModel):
    run_id:       str
    status:       str
    component_count: int
    arb_finding_count: int
    output_file:  str
    result:       ExtractionResult


class EvaluateAcceptedResponse(BaseModel):
    job_id:    str
    status:    JobStatus
    message:   str
    poll_url:  str


class JobStatusResponse(BaseModel):
    job_id:      str
    status:      JobStatus
    result:      Optional[Dict[str, Any]] = None
    error:       Optional[str]            = None
    output_files: List[str]              = Field(default_factory=list)