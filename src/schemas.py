"""
All Pydantic v2 I/O models for every strategy step and run record type.

This file is the single source of truth for data shapes. Inference code,
evaluation code, and analysis code all import from here. Do not define schema
classes anywhere else.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

# ── Shared vocabulary ──────────────────────────────────────────────────────────

Verdict = Literal["same", "different", "unclear"]
Confidence = Literal["high", "medium", "low"]
ComparisonStatus = Literal["agree", "conflict", "silent"]
EvidenceQuality = Literal["rich", "partial", "sparse"]

# ── Strategy output schemas ────────────────────────────────────────────────────


class DirectOutput(BaseModel):
    verdict: Verdict
    confidence: Confidence
    explanation: str


class SelfConsistencyOutput(BaseModel):
    replicates: list[DirectOutput]
    majority_verdict: Literal["same", "different", "unclear", "no_consensus"]
    agreement_rate: float = Field(ge=0.0, le=1.0)


# ── Agentic step schemas ───────────────────────────────────────────────────────


class EvidenceSummary(BaseModel):
    """Output of extract.py (steps 1 & 2). One instance per record."""

    function: str
    domain: str
    authors: list[str] = Field(default_factory=list)
    organisation: str | None = None
    repositories: list[str] = Field(default_factory=list)
    identifiers: list[str] = Field(default_factory=list)
    active_period: str | None = None
    evidence_quality: EvidenceQuality
    missing: list[str] = Field(default_factory=list)


class FieldComparison(BaseModel):
    status: ComparisonStatus
    note: str


class DiagnosisComparison(BaseModel):
    function: FieldComparison
    domain: FieldComparison
    authors: FieldComparison
    repositories: FieldComparison
    identifiers: FieldComparison


class Diagnosis(BaseModel):
    """Output of diagnose.py (step 3)."""

    comparison: DiagnosisComparison
    overall_signal: Literal["same", "different", "ambiguous"]
    sufficient: bool
    missing_evidence: str | None = None


class TargetedEvidence(BaseModel):
    """Output of targeted.py (step 4, conditional on sufficient=False)."""

    gap_addressed: str
    found: bool
    extracted: str | None = None
    source: str
    interpretation: str


class Decision(BaseModel):
    """Output of decide.py (step 5)."""

    verdict: Verdict
    confidence: Confidence
    primary_signal: str
    contradictions: str | None = None
    reasoning: str


class Verification(BaseModel):
    """Output of verify.py (step 6)."""

    confirmed: bool
    issues: str | None = None
    revised_verdict: Verdict | None = None
    revised_confidence: Confidence | None = None


# ── Run output schemas ─────────────────────────────────────────────────────────


class DirectRecord(BaseModel):
    """One line in outputs.jsonl for direct and self_consistency strategies."""

    case_id: str
    model_id: str
    strategy: Literal["direct", "self_consistency"]
    replicate: int
    verdict: Verdict
    confidence: Confidence
    explanation: str
    raw_response: str
    parsed_ok: bool
    prompt_tokens: int
    completion_tokens: int
    latency_sec: float


class AgenticStepResult(BaseModel):
    """Per-step metrics and output inside an AgenticRecord."""

    prompt_tokens: int
    completion_tokens: int
    latency_sec: float
    output: dict[str, Any] | None
    parsed_ok: bool


class AgenticSteps(BaseModel):
    extract_a: AgenticStepResult
    extract_b: AgenticStepResult
    diagnosis: AgenticStepResult
    targeted_retrieval: AgenticStepResult | None
    decision: AgenticStepResult
    verification: AgenticStepResult


class AgenticRecord(BaseModel):
    """One line in outputs.jsonl for the agentic strategy."""

    case_id: str
    model_id: str
    strategy: Literal["agentic"]
    steps: AgenticSteps
    branch_taken: Literal["no_targeted_retrieval", "targeted_retrieval"]
    final_verdict: Verdict
    final_confidence: Confidence
    primary_signal: str
    verification_changed_verdict: bool
    parsed_ok: bool
    total_prompt_tokens: int
    total_completion_tokens: int
    total_latency_sec: float


class ErrorRecord(BaseModel):
    """One line in errors.jsonl for any failed case."""

    case_id: str
    model_id: str
    strategy: str
    step: str
    error_type: Literal["parse_error", "oom", "timeout", "empty_response"]
    raw_response: str
    message: str


class RunManifest(BaseModel):
    """manifest.json written once per completed run directory."""

    run_id: str
    model: str
    strategy: str
    dataset: str
    subset: str
    prompt_version: str
    temperature: float
    git_commit: str
    started_at: datetime
    completed_at: datetime
    host: str
    gpu_model: str
    gpu_count: int
    python_version: str
    transformers_version: str
    accelerate_version: str
    pydantic_version: str
