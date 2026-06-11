"""Tests for Phase 7 deterministic decision generation."""

from __future__ import annotations

from datetime import date

import pytest

from src.confidence import ConfidenceEngine
from src.config import EngineConfig
from src.insights import DecisionGenerationError, InsightEngine
from src.models import (
    AnomalyCandidate,
    CandidateType,
    CandidateValidationResult,
    ConfidenceBand,
    ConfidenceScore,
    DecisionGenerationResult,
    DecisionState,
    DecisionType,
    DetectorVote,
    MetricName,
    Pattern,
    PatternDirection,
    PatternKind,
    ValidationStatus,
)


def _pattern(**overrides: object) -> Pattern:
    values = {
        "pattern_id": "pat_1",
        "user_id": "user_1",
        "metric": MetricName.STEPS,
        "pattern_kind": PatternKind.ACTIVITY_INCREASE,
        "direction": PatternDirection.INCREASING,
        "start_date": date(2026, 1, 1),
        "end_date": date(2026, 1, 8),
        "observation_count": 8,
        "trend_slope": 150.0,
        "relative_slope": 0.03,
        "trend_r2": 0.90,
        "net_percentage_change": 0.25,
        "consistency_score": 0.80,
        "strength": 0.75,
        "reason": "steps increased consistently",
        "evidence_ids": ["ev_pat_1"],
        "trace_id": "trace_pattern",
    }
    values.update(overrides)
    return Pattern(**values)


def _anomaly(**overrides: object) -> AnomalyCandidate:
    values = {
        "anomaly_id": "anom_1",
        "metric": MetricName.STEPS,
        "user_id": "user_1",
        "timestamp": date(2026, 1, 5),
        "expected_behavior": "expected steps near 5000",
        "observed_behavior": "observed steps=12000",
        "detector_votes": [
            DetectorVote(
                detector_name="z_score",
                fired=True,
                score=0.90,
                reason="value is far from baseline",
            )
        ],
        "detector_agreement": 1 / 3,
        "severity": 0.75,
        "observation_count": 8,
        "repeatability_score": 0.60,
        "root_cause_reason": "steps was above baseline",
    }
    values.update(overrides)
    return AnomalyCandidate(**values)


def _validation(
    candidate_id: str = "pat_1",
    candidate_type: CandidateType = CandidateType.PATTERN,
    **overrides: object,
) -> CandidateValidationResult:
    values = {
        "candidate_id": candidate_id,
        "candidate_type": candidate_type,
        "user_id": "user_1",
        "metric": MetricName.STEPS,
        "passed": True,
        "status": ValidationStatus.VALID,
        "passed_checks": ["sample_size", "effect_size", "consistency"],
        "failed_checks": [],
        "reason": "validation passed",
        "evidence_strength": 1.0,
        "effect_size_score": 0.85,
        "consistency_score": 0.90,
        "detector_agreement": 1 / 3 if candidate_type == CandidateType.ANOMALY else 0.0,
    }
    values.update(overrides)
    return CandidateValidationResult(**values)


def _confidence(decision_id: str, validation: CandidateValidationResult) -> ConfidenceScore:
    return ConfidenceEngine().score(decision_id, validation)


def _low_confidence(decision_id: str) -> ConfidenceScore:
    return ConfidenceScore(
        confidence_id=f"conf_{decision_id}",
        owner_decision_id=decision_id,
        score=0.50,
        confidence_band=ConfidenceBand.MEDIUM,
        components={
            "evidence_strength": 0.50,
            "effect_size": 0.50,
            "consistency": 0.50,
            "detector_agreement": 1.0,
            "validation_status": 1.0,
        },
        explanation="test confidence below threshold",
    )


def test_validated_pattern_creates_registered_insight() -> None:
    engine = InsightEngine()
    pattern = _pattern()
    validation = _validation()
    decision_id = engine.decision_id_for_candidate(pattern.pattern_id)
    confidence = _confidence(decision_id, validation)

    result = engine.generate([pattern], [], [validation], [confidence])

    assert len(result.insights) == 1
    insight = result.insights[0]
    assert insight.decision_id == decision_id
    assert insight.decision_state == DecisionState.VALIDATED
    assert insight.evidence_ids == ["ev_pat_1"]
    assert insight.confidence_id == confidence.confidence_id
    assert insight.confidence == confidence.score
    assert insight.confidence_band == confidence.confidence_band
    assert insight.supporting_evidence_references == ["ev_pat_1"]
    assert result.decision_registry.records[decision_id].decision_type == DecisionType.INSIGHT


def test_validated_anomaly_candidate_creates_registered_anomaly() -> None:
    engine = InsightEngine()
    anomaly = _anomaly()
    validation = _validation("anom_1", CandidateType.ANOMALY)
    decision_id = engine.decision_id_for_candidate(anomaly.anomaly_id)
    confidence = _confidence(decision_id, validation)

    result = engine.generate([], [anomaly], [validation], [confidence])

    assert len(result.anomalies) == 1
    finalized = result.anomalies[0]
    assert finalized.decision_id == decision_id
    assert finalized.decision_state == DecisionState.VALIDATED
    assert finalized.expected_behavior == anomaly.expected_behavior
    assert finalized.observed_behavior == anomaly.observed_behavior
    assert finalized.detector_agreement == anomaly.detector_agreement
    assert finalized.severity == anomaly.severity
    assert finalized.root_cause_reason == anomaly.root_cause_reason
    assert finalized.confidence == confidence.score
    assert finalized.confidence_band == confidence.confidence_band
    assert result.decision_registry.records[decision_id].decision_type == DecisionType.ANOMALY


def test_failed_validation_creates_abstention() -> None:
    engine = InsightEngine()
    pattern = _pattern()
    validation = _validation(
        passed=False,
        status=ValidationStatus.ABSTAIN,
        passed_checks=["sample_size"],
        failed_checks=["effect_size"],
        reason="validation failed: effect_size",
    )
    decision_id = engine.decision_id_for_candidate(pattern.pattern_id)
    confidence = _confidence(decision_id, validation)

    result = engine.generate([pattern], [], [validation], [confidence])

    assert result.insights == []
    assert len(result.abstentions) == 1
    abstention = result.abstentions[0]
    assert abstention.decision_id == decision_id
    assert abstention.decision_state == DecisionState.ABSTAINED
    assert abstention.failed_checks == ["effect_size"]
    assert abstention.confidence == confidence.score
    assert result.decision_registry.records[decision_id].decision_type == DecisionType.ABSTENTION


def test_confidence_threshold_creates_abstention_for_valid_candidate() -> None:
    engine = InsightEngine(EngineConfig(confidence_threshold=0.75))
    pattern = _pattern()
    validation = _validation()
    decision_id = engine.decision_id_for_candidate(pattern.pattern_id)
    confidence = _low_confidence(decision_id)

    result = engine.generate([pattern], [], [validation], [confidence])

    assert result.insights == []
    assert len(result.abstentions) == 1
    assert result.abstentions[0].failed_checks == ["confidence_threshold"]
    assert "below threshold" in result.abstentions[0].reason


def test_registry_completeness_and_decision_linkage_integrity() -> None:
    engine = InsightEngine()
    pattern = _pattern()
    anomaly = _anomaly()
    pattern_validation = _validation()
    anomaly_validation = _validation("anom_1", CandidateType.ANOMALY)
    pattern_decision_id = engine.decision_id_for_candidate(pattern.pattern_id)
    anomaly_decision_id = engine.decision_id_for_candidate(anomaly.anomaly_id)

    result = engine.generate(
        [pattern],
        [anomaly],
        [pattern_validation, anomaly_validation],
        [
            _confidence(pattern_decision_id, pattern_validation),
            _confidence(anomaly_decision_id, anomaly_validation),
        ],
    )

    generated_ids = {
        decision.decision_id
        for collection in (result.insights, result.anomalies, result.abstentions)
        for decision in collection
    }
    assert generated_ids == set(result.decision_registry.records)
    for decision in [*result.insights, *result.anomalies, *result.abstentions]:
        record = result.decision_registry.records[decision.decision_id]
        assert record.evidence_ids == decision.evidence_ids
        assert record.confidence_id == decision.confidence_id
        assert record.trace_id == decision.trace_id
        assert record.validation_result.candidate_id in {pattern.pattern_id, anomaly.anomaly_id}


def test_confidence_linkage_integrity_rejects_missing_confidence() -> None:
    engine = InsightEngine()
    pattern = _pattern()
    validation = _validation()

    with pytest.raises(DecisionGenerationError, match="confidence linkage failed"):
        engine.generate([pattern], [], [validation], [])


def test_orphan_reference_prevention_rejects_extra_validation_and_confidence() -> None:
    engine = InsightEngine()
    pattern = _pattern()
    validation = _validation()
    extra_validation = _validation("pat_orphan")
    decision_id = engine.decision_id_for_candidate(pattern.pattern_id)
    confidence = _confidence(decision_id, validation)

    with pytest.raises(DecisionGenerationError, match="candidate validation linkage failed"):
        engine.generate([pattern], [], [validation, extra_validation], [confidence])


def test_deterministic_decision_ids_for_identical_inputs() -> None:
    engine = InsightEngine()
    pattern = _pattern()
    validation = _validation()
    decision_id = engine.decision_id_for_candidate(pattern.pattern_id)
    confidence = _confidence(decision_id, validation)

    first = engine.generate([pattern], [], [validation], [confidence])
    second = engine.generate([pattern], [], [validation], [confidence])

    assert first.insights[0].decision_id == second.insights[0].decision_id == "dec_pat_1"


def test_decision_generation_result_rejects_registry_orphans() -> None:
    engine = InsightEngine()
    pattern = _pattern()
    validation = _validation()
    decision_id = engine.decision_id_for_candidate(pattern.pattern_id)
    confidence = _confidence(decision_id, validation)
    result = engine.generate([pattern], [], [validation], [confidence])
    registry = result.decision_registry
    registry.records.pop(decision_id)

    with pytest.raises(ValueError, match="registry completeness"):
        DecisionGenerationResult(insights=result.insights, decision_registry=registry)
