"""Analysis verdict, citation, and response schemas."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field


class RuleStatus(str, Enum):
    PASS = "PASS"
    WARN = "WARN"
    FAIL = "FAIL"
    UNKNOWN = "UNKNOWN"


class Severity(str, Enum):
    INFO = "INFO"
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


SEVERITY_ORDER: dict[Severity, int] = {
    Severity.INFO: 0,
    Severity.LOW: 1,
    Severity.MEDIUM: 2,
    Severity.HIGH: 3,
}


class Citation(BaseModel):
    """Retrieved legal chunk supporting a rule verdict or summary advice."""

    chunk_id: str
    law_name: str
    article_id: str
    article_title: str = ""
    excerpt: str
    score: float = 0.0


class RuleEvidence(BaseModel):
    """Structured evidence produced by a deterministic rule."""

    contract_value: str | None = None
    reference_value: str | None = None
    detail: str = ""
    computed_metrics: dict[str, Any] = Field(default_factory=dict)


class RuleResult(BaseModel):
    """Single deterministic check result with optional supporting legal citations."""

    rule_id: str
    status: RuleStatus
    severity: Severity
    title: str
    evidence: RuleEvidence
    citations: list[Citation] = Field(default_factory=list)


class AnalysisSummary(BaseModel):
    """Aggregate summary across all evaluated rules."""

    risk_count: int
    warn_count: int
    highest_severity: Severity
    domain: Literal["lease", "labor"]


class AnalysisResponse(BaseModel):
    """Full response returned by the v2 contract analysis pipeline."""

    analysis_id: str
    domain: Literal["lease", "labor"]
    summary: AnalysisSummary
    rules: list[RuleResult]
    citations: list[Citation] = Field(default_factory=list)
    advice: str
    grounding_warnings: list[str] = Field(default_factory=list)
    latency_ms: dict[str, float] = Field(default_factory=dict)
    advisor_mode: str = "template"
