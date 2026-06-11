"""Tests for pre-decision evidence validation and abstention generation."""

from __future__ import annotations

from datetime import date

import pytest

from src.config import EvidenceValidationConfig
from src.evidence import EvidenceValidationEngine, EvidenceValidationError
from src.models import (
    AnomalyCandidate,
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


def test_sample_size_validation_fails_below_threshold() -> None:
    validator = EvidenceValidationEngine(EvidenceValidationConfig(min_observations=5))

    result = validator.validate(_pattern(observation_count=4))

    assert result.status == ValidationStatus.ABSTAIN
    assert "sample_size" in result.failed_checks
    assert "validation failed" in result.reason


def test_pattern_effect_size_validation_uses_relative_slope_and_percentage_change() -> None:
    validator = EvidenceValidationEngine()

    result = validator.validate(_pattern(relative_slope=0.001, net_percentage_change=0.02))

    assert result.status == ValidationStatus.ABSTAIN
    assert "effect_size" in result.failed_checks
    assert result.effect_size_score < 1.0


def test_pattern_consistency_validation_uses_trend_and_consistency_score() -> None:
    validator = EvidenceValidationEngine()

    result = validator.validate(_pattern(trend_r2=0.20, consistency_score=0.30))

    assert result.status == ValidationStatus.ABSTAIN
    assert "consistency" in result.failed_checks
    assert result.consistency_score < 1.0


def test_anomaly_validation_uses_agreement_severity_and_repeatability() -> None:
    validator = EvidenceValidationEngine()

    result = validator.validate(
        _anomaly(detector_agreement=0.20, severity=0.25, repeatability_score=0.10)
    )

    assert result.status == ValidationStatus.ABSTAIN
    assert "effect_size" in result.failed_checks
    assert "consistency" in result.failed_checks
    assert result.detector_agreement == 0.20


def test_valid_candidates_pass_all_checks() -> None:
    validator = EvidenceValidationEngine()

    pattern_result = validator.validate(_pattern())
    anomaly_result = validator.validate(_anomaly())

    assert pattern_result.status == ValidationStatus.VALID
    assert anomaly_result.status == ValidationStatus.VALID
    assert pattern_result.failed_checks == []
    assert anomaly_result.failed_checks == []


def test_abstention_generation_includes_decision_id_failed_checks_and_reason() -> None:
    validator = EvidenceValidationEngine()
    validation = validator.validate(_pattern(observation_count=2))

    abstention = validator.abstain(validation, sequence=7, trace_id="trace_1")

    assert abstention is not None
    assert abstention.decision_id == "abs_7_pat_1"
    assert abstention.failed_checks == ["sample_size"]
    assert abstention.reason == validation.reason
    assert abstention.trace_id == "trace_1"


def test_invalid_evidence_handling_rejects_unsupported_input() -> None:
    validator = EvidenceValidationEngine()

    with pytest.raises(EvidenceValidationError, match="Pattern or AnomalyCandidate"):
        validator.validate("not a candidate")  # type: ignore[arg-type]
