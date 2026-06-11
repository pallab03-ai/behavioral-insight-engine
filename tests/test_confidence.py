"""Tests for explainable confidence scoring."""

from __future__ import annotations

from src.confidence import ConfidenceEngine, ConfidenceScoringError
from src.models import (
    CandidateType,
    CandidateValidationResult,
    ConfidenceBand,
    MetricName,
    ValidationStatus,
)


def _validation(**overrides: object) -> CandidateValidationResult:
    values = {
        "candidate_id": "pat_1",
        "candidate_type": CandidateType.PATTERN,
        "user_id": "user_1",
        "metric": MetricName.STEPS,
        "passed": True,
        "status": ValidationStatus.VALID,
        "passed_checks": ["sample_size", "effect_size", "consistency"],
        "failed_checks": [],
        "reason": "validation passed",
        "evidence_strength": 1.0,
        "effect_size_score": 0.80,
        "consistency_score": 0.90,
        "detector_agreement": 0.0,
    }
    values.update(overrides)
    return CandidateValidationResult(**values)


def test_confidence_score_is_bounded() -> None:
    confidence = ConfidenceEngine().score("dec_1", _validation())

    assert 0.0 <= confidence.score <= 1.0
    assert all(0.0 <= value <= 1.0 for value in confidence.components.values())


def test_confidence_monotonicity_increases_with_stronger_validation_components() -> None:
    engine = ConfidenceEngine()
    weaker = _validation(evidence_strength=0.50, effect_size_score=0.40, consistency_score=0.45)
    stronger = _validation(evidence_strength=1.0, effect_size_score=0.90, consistency_score=0.95)

    weaker_score = engine.score("dec_weak", weaker)
    stronger_score = engine.score("dec_strong", stronger)

    assert stronger_score.score > weaker_score.score


def test_confidence_explainability_includes_required_components() -> None:
    confidence = ConfidenceEngine().score("dec_1", _validation())

    assert confidence.confidence_id == "conf_dec_1"
    assert confidence.owner_decision_id == "dec_1"
    assert set(confidence.components) == {
        "evidence_strength",
        "effect_size",
        "consistency",
        "detector_agreement",
        "validation_status",
    }
    assert "evidence strength" in confidence.explanation
    assert "validation status is valid" in confidence.explanation


def test_confidence_band_is_derived_from_score() -> None:
    engine = ConfidenceEngine()
    low = _validation(
        status=ValidationStatus.ABSTAIN,
        evidence_strength=0.0,
        effect_size_score=0.0,
        consistency_score=0.0,
    )
    medium = _validation(evidence_strength=0.50, effect_size_score=0.50, consistency_score=0.50)
    high = _validation(evidence_strength=1.0, effect_size_score=1.0, consistency_score=1.0)

    assert engine.score("dec_low", low).confidence_band == ConfidenceBand.LOW
    assert engine.score("dec_medium", medium).confidence_band == ConfidenceBand.MEDIUM
    assert engine.score("dec_high", high).confidence_band == ConfidenceBand.HIGH


def test_failed_validation_lowers_confidence() -> None:
    engine = ConfidenceEngine()
    valid = _validation(status=ValidationStatus.VALID)
    failed = _validation(
        passed=False,
        status=ValidationStatus.ABSTAIN,
        passed_checks=["sample_size"],
        failed_checks=["effect_size", "consistency"],
        reason="validation failed",
        effect_size_score=0.10,
        consistency_score=0.10,
    )

    assert engine.score("dec_valid", valid).score > engine.score("dec_failed", failed).score


def test_anomaly_confidence_uses_detector_agreement_component() -> None:
    engine = ConfidenceEngine()
    low_agreement = _validation(
        candidate_id="anom_1",
        candidate_type=CandidateType.ANOMALY,
        detector_agreement=1 / 3,
    )
    high_agreement = _validation(
        candidate_id="anom_2",
        candidate_type=CandidateType.ANOMALY,
        detector_agreement=1.0,
    )

    low_score = engine.score("anom_dec_1", low_agreement)
    high_score = engine.score("anom_dec_2", high_agreement)

    assert low_score.components["detector_agreement"] == 1 / 3
    assert high_score.components["detector_agreement"] == 1.0
    assert high_score.score > low_score.score


def test_invalid_confidence_input_is_rejected() -> None:
    engine = ConfidenceEngine()

    try:
        engine.score("", _validation())
    except ConfidenceScoringError as exc:
        assert "owner_decision_id" in str(exc)
    else:  # pragma: no cover - defensive branch for assertion clarity.
        raise AssertionError("expected ConfidenceScoringError")
