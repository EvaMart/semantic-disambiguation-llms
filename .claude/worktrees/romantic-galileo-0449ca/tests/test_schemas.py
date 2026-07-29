"""
Smoke tests for src/schemas.py.

Goal: verify that every schema class can be imported and instantiated with
valid data, and that Pydantic rejects obviously invalid values. No GPU, no
network, no fixtures beyond inline dicts.
"""

import pytest
from pydantic import ValidationError

from src.schemas import (
    AgenticRecord,
    AgenticStepResult,
    AgenticSteps,
    Decision,
    Diagnosis,
    DiagnosisComparison,
    DirectOutput,
    DirectRecord,
    ErrorRecord,
    EvidenceSummary,
    FieldComparison,
    RunManifest,
    SelfConsistencyOutput,
    TargetedEvidence,
    Verification,
)


# ── Fixtures (inline dicts) ────────────────────────────────────────────────────

DIRECT_OUTPUT = {"verdict": "same", "confidence": "high", "explanation": "They match."}

EVIDENCE_SUMMARY = {
    "function": "Sequence alignment",
    "domain": "Bioinformatics",
    "authors": ["Smith, J."],
    "evidence_quality": "rich",
}

FIELD_COMPARISON = {"status": "agree", "note": "Both mention BLAST."}

DIAGNOSIS_COMPARISON = {
    "function": FIELD_COMPARISON,
    "domain": FIELD_COMPARISON,
    "authors": FIELD_COMPARISON,
    "repositories": FIELD_COMPARISON,
    "identifiers": FIELD_COMPARISON,
}

DECISION = {
    "verdict": "same",
    "confidence": "high",
    "primary_signal": "Identical repository URL.",
    "reasoning": "Both records point to the same GitHub repository.",
}

VERIFICATION = {"confirmed": True}

STEP_RESULT = {
    "prompt_tokens": 100,
    "completion_tokens": 50,
    "latency_sec": 1.2,
    "output": {"verdict": "same"},
    "parsed_ok": True,
}

AGENTIC_STEPS = {
    "extract_a": STEP_RESULT,
    "extract_b": STEP_RESULT,
    "diagnosis": STEP_RESULT,
    "targeted_retrieval": None,
    "decision": STEP_RESULT,
    "verification": STEP_RESULT,
}


# ── Strategy output schemas ────────────────────────────────────────────────────


def test_direct_output_valid():
    m = DirectOutput(**DIRECT_OUTPUT)
    assert m.verdict == "same"
    assert m.confidence == "high"


def test_direct_output_rejects_bad_verdict():
    with pytest.raises(ValidationError):
        DirectOutput(verdict="yes", confidence="high", explanation="x")


def test_self_consistency_output():
    replicate = DirectOutput(**DIRECT_OUTPUT)
    m = SelfConsistencyOutput(
        replicates=[replicate, replicate],
        majority_verdict="same",
        agreement_rate=1.0,
    )
    assert m.agreement_rate == 1.0


def test_self_consistency_rejects_bad_agreement_rate():
    replicate = DirectOutput(**DIRECT_OUTPUT)
    with pytest.raises(ValidationError):
        SelfConsistencyOutput(
            replicates=[replicate],
            majority_verdict="same",
            agreement_rate=1.5,  # > 1.0
        )


def test_self_consistency_no_consensus_verdict():
    replicate = DirectOutput(**DIRECT_OUTPUT)
    m = SelfConsistencyOutput(
        replicates=[replicate],
        majority_verdict="no_consensus",
        agreement_rate=0.0,
    )
    assert m.majority_verdict == "no_consensus"


# ── Agentic step schemas ───────────────────────────────────────────────────────


def test_evidence_summary_minimal():
    m = EvidenceSummary(**EVIDENCE_SUMMARY)
    assert m.organisation is None
    assert m.missing == []


def test_evidence_summary_rejects_bad_quality():
    bad = {**EVIDENCE_SUMMARY, "evidence_quality": "excellent"}
    with pytest.raises(ValidationError):
        EvidenceSummary(**bad)


def test_field_comparison():
    m = FieldComparison(**FIELD_COMPARISON)
    assert m.status == "agree"


def test_diagnosis_comparison():
    DiagnosisComparison(**DIAGNOSIS_COMPARISON)


def test_diagnosis_sufficient_true():
    m = Diagnosis(
        comparison=DiagnosisComparison(**DIAGNOSIS_COMPARISON),
        overall_signal="same",
        sufficient=True,
    )
    assert m.missing_evidence is None


def test_diagnosis_sufficient_false():
    m = Diagnosis(
        comparison=DiagnosisComparison(**DIAGNOSIS_COMPARISON),
        overall_signal="ambiguous",
        sufficient=False,
        missing_evidence="Need repository URL for record B.",
    )
    assert m.missing_evidence is not None


def test_targeted_evidence():
    m = TargetedEvidence(
        gap_addressed="Repository URL for record B",
        found=True,
        extracted="https://github.com/example/tool",
        source="record_b README",
        interpretation="Confirms same repository as record A.",
    )
    assert m.found is True


def test_decision():
    m = Decision(**DECISION)
    assert m.contradictions is None


def test_verification_confirmed():
    m = Verification(**VERIFICATION)
    assert m.confirmed is True
    assert m.revised_verdict is None
    assert m.revised_confidence is None


def test_verification_revised():
    m = Verification(
        confirmed=False,
        issues="Repository URLs differ.",
        revised_verdict="different",
        revised_confidence="high",
    )
    assert m.revised_verdict == "different"


def test_verification_rejects_bad_revised_verdict():
    with pytest.raises(ValidationError):
        Verification(confirmed=False, revised_verdict="maybe")


# ── Run output schemas ─────────────────────────────────────────────────────────


def test_direct_record():
    m = DirectRecord(
        case_id="conflict_000001",
        model_id="Qwen3-27B",
        strategy="direct",
        replicate=0,
        verdict="same",
        confidence="high",
        explanation="Match confirmed.",
        raw_response='{"verdict":"same"}',
        parsed_ok=True,
        prompt_tokens=400,
        completion_tokens=80,
        latency_sec=3.2,
    )
    assert m.strategy == "direct"


def test_direct_record_rejects_bad_strategy():
    with pytest.raises(ValidationError):
        DirectRecord(
            case_id="x",
            model_id="x",
            strategy="agentic",  # wrong literal for DirectRecord
            replicate=0,
            verdict="same",
            confidence="high",
            explanation="x",
            raw_response="x",
            parsed_ok=True,
            prompt_tokens=1,
            completion_tokens=1,
            latency_sec=1.0,
        )


def test_agentic_step_result():
    AgenticStepResult(**STEP_RESULT)


def test_agentic_steps_with_null_targeted():
    m = AgenticSteps(**AGENTIC_STEPS)
    assert m.targeted_retrieval is None


def test_agentic_record():
    m = AgenticRecord(
        case_id="conflict_000001",
        model_id="Qwen3-27B",
        strategy="agentic",
        steps=AgenticSteps(**AGENTIC_STEPS),
        branch_taken="no_targeted_retrieval",
        final_verdict="same",
        final_confidence="high",
        primary_signal="Identical repository URL.",
        verification_changed_verdict=False,
        parsed_ok=True,
        total_prompt_tokens=500,
        total_completion_tokens=250,
        total_latency_sec=14.3,
    )
    assert m.branch_taken == "no_targeted_retrieval"


def test_error_record():
    m = ErrorRecord(
        case_id="conflict_000002",
        model_id="Qwen3-27B",
        strategy="agentic",
        step="extract_a",
        error_type="parse_error",
        raw_response="not json",
        message="JSONDecodeError: ...",
    )
    assert m.error_type == "parse_error"


def test_error_record_rejects_unknown_error_type():
    with pytest.raises(ValidationError):
        ErrorRecord(
            case_id="x",
            model_id="x",
            strategy="agentic",
            step="extract_a",
            error_type="network_error",  # not in Literal
            raw_response="",
            message="",
        )


def test_run_manifest():
    from datetime import timezone

    m = RunManifest(
        run_id="20260601_qwen27_direct_full",
        model="Qwen3-27B",
        strategy="direct",
        dataset="conflicts_1000",
        subset="full",
        prompt_version="direct_v1",
        temperature=0.0,
        git_commit="abc123",
        started_at="2026-06-01T09:00:00Z",
        completed_at="2026-06-01T11:23:00Z",
        host="mn5-login1",
        gpu_model="NVIDIA H100 80GB HBM3",
        gpu_count=4,
        python_version="3.11.4",
        transformers_version="4.47.0",
        accelerate_version="1.2.0",
        pydantic_version="2.9.0",
    )
    assert m.gpu_count == 4
