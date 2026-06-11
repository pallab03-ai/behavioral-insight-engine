"""Evidence validation for pre-decision pattern and anomaly candidates."""

from __future__ import annotations

from collections.abc import Iterable

from src.config import DEFAULT_CONFIG, EvidenceValidationConfig
from src.models import (
    Abstention,
    AnomalyCandidate,
    CandidateType,
    CandidateValidationResult,
    Pattern,
    ValidationStatus,
)


class EvidenceValidationError(ValueError):
    """Raised when validation receives unsupported or malformed inputs."""


class EvidenceValidationEngine:
    """Validate candidate sufficiency before insights or anomalies become decisions."""

    def __init__(self, config: EvidenceValidationConfig | None = None) -> None:
        """Create an evidence validator with explicit thresholds."""
        self.config = config or DEFAULT_CONFIG.evidence_validation

    def validate(self, candidate: Pattern | AnomalyCandidate) -> CandidateValidationResult:
        """Validate one pre-decision candidate."""
        if isinstance(candidate, Pattern):
            return self.validate_pattern(candidate)
        if isinstance(candidate, AnomalyCandidate):
            return self.validate_anomaly(candidate)
        raise EvidenceValidationError(
            "evidence validation requires a Pattern or AnomalyCandidate input"
        )

    def validate_all(
        self, candidates: Iterable[Pattern | AnomalyCandidate]
    ) -> list[CandidateValidationResult]:
        """Validate candidates deterministically in input order."""
        return [self.validate(candidate) for candidate in candidates]

    def validate_pattern(self, pattern: Pattern) -> CandidateValidationResult:
        """Validate sample size, effect size, and consistency for a pattern candidate."""
        passed_checks: list[str] = []
        failed_checks: list[str] = []

        sample_size_score = self._sample_size_score(pattern.observation_count)
        self._record_check(
            passed_checks,
            failed_checks,
            "sample_size",
            pattern.observation_count >= self.config.min_observations,
        )

        relative_slope = pattern.relative_slope
        if relative_slope is None:
            relative_slope = self._fallback_relative_slope(pattern)
        percentage_change = abs(pattern.net_percentage_change or 0.0)
        relative_slope_score = self._threshold_score(
            relative_slope, self.config.min_pattern_relative_slope
        )
        percentage_change_score = self._threshold_score(
            percentage_change, self.config.min_pattern_percentage_change
        )
        effect_size_score = min(relative_slope_score, percentage_change_score)
        self._record_check(
            passed_checks,
            failed_checks,
            "effect_size",
            relative_slope >= self.config.min_pattern_relative_slope
            and percentage_change >= self.config.min_pattern_percentage_change,
        )

        trend_score = self._threshold_score(pattern.trend_r2, self.config.min_pattern_trend_r2)
        consistency_component = self._threshold_score(
            pattern.consistency_score, self.config.min_pattern_consistency_score
        )
        consistency_score = min(trend_score, consistency_component)
        self._record_check(
            passed_checks,
            failed_checks,
            "consistency",
            pattern.trend_r2 >= self.config.min_pattern_trend_r2
            and pattern.consistency_score >= self.config.min_pattern_consistency_score,
        )

        return self._result(
            candidate_id=pattern.pattern_id,
            candidate_type=CandidateType.PATTERN,
            user_id=pattern.user_id,
            metric=pattern.metric,
            passed_checks=passed_checks,
            failed_checks=failed_checks,
            evidence_strength=sample_size_score,
            effect_size_score=effect_size_score,
            consistency_score=consistency_score,
            detector_agreement=0.0,
        )

    def validate_anomaly(self, anomaly: AnomalyCandidate) -> CandidateValidationResult:
        """Validate sample size, effect size, and consistency for an anomaly candidate."""
        passed_checks: list[str] = []
        failed_checks: list[str] = []

        sample_size_score = self._sample_size_score(anomaly.observation_count)
        self._record_check(
            passed_checks,
            failed_checks,
            "sample_size",
            anomaly.observation_count >= self.config.min_observations,
        )

        agreement_score = self._threshold_score(
            anomaly.detector_agreement, self.config.min_anomaly_detector_agreement
        )
        severity_score = self._threshold_score(anomaly.severity, self.config.min_anomaly_severity)
        effect_size_score = min(agreement_score, severity_score)
        self._record_check(
            passed_checks,
            failed_checks,
            "effect_size",
            anomaly.detector_agreement >= self.config.min_anomaly_detector_agreement
            and anomaly.severity >= self.config.min_anomaly_severity,
        )

        repeatability_score = self._threshold_score(
            anomaly.repeatability_score, self.config.min_anomaly_repeatability_score
        )
        consistency_score = min(agreement_score, repeatability_score)
        self._record_check(
            passed_checks,
            failed_checks,
            "consistency",
            anomaly.detector_agreement >= self.config.min_anomaly_detector_agreement
            and anomaly.repeatability_score >= self.config.min_anomaly_repeatability_score,
        )

        return self._result(
            candidate_id=anomaly.anomaly_id,
            candidate_type=CandidateType.ANOMALY,
            user_id=anomaly.user_id,
            metric=anomaly.metric,
            passed_checks=passed_checks,
            failed_checks=failed_checks,
            evidence_strength=sample_size_score,
            effect_size_score=effect_size_score,
            consistency_score=consistency_score,
            detector_agreement=anomaly.detector_agreement,
        )

    def abstain(
        self,
        validation: CandidateValidationResult,
        sequence: int = 1,
        trace_id: str = "validation",
    ) -> Abstention | None:
        """Generate an abstention decision for a failed candidate validation."""
        if validation.status == ValidationStatus.VALID:
            return None
        return Abstention(
            decision_id=f"abs_{sequence}_{validation.candidate_id}",
            user_id=validation.user_id,
            metric=validation.metric,
            reason=validation.reason,
            failed_checks=validation.failed_checks,
            trace_id=trace_id,
        )

    def abstain_all(
        self,
        validations: Iterable[CandidateValidationResult],
        trace_id: str = "validation",
    ) -> list[Abstention]:
        """Generate abstentions for every invalid or abstained validation result."""
        abstentions: list[Abstention] = []
        for sequence, validation in enumerate(validations, start=1):
            abstention = self.abstain(validation, sequence=sequence, trace_id=trace_id)
            if abstention is not None:
                abstentions.append(abstention)
        return abstentions

    def _result(
        self,
        *,
        candidate_id: str,
        candidate_type: CandidateType,
        user_id: str,
        metric: object,
        passed_checks: list[str],
        failed_checks: list[str],
        evidence_strength: float,
        effect_size_score: float,
        consistency_score: float,
        detector_agreement: float,
    ) -> CandidateValidationResult:
        """Build a bounded validation result with an explicit status and reason."""
        status = ValidationStatus.VALID if not failed_checks else ValidationStatus.ABSTAIN
        reason = (
            "validation passed: sample size, effect size, and consistency checks passed"
            if status == ValidationStatus.VALID
            else f"validation failed: {', '.join(failed_checks)}"
        )
        return CandidateValidationResult(
            candidate_id=candidate_id,
            candidate_type=candidate_type,
            user_id=user_id,
            metric=metric,
            passed=status == ValidationStatus.VALID,
            status=status,
            passed_checks=passed_checks,
            failed_checks=failed_checks,
            reason=reason,
            evidence_strength=self._bounded(evidence_strength),
            effect_size_score=self._bounded(effect_size_score),
            consistency_score=self._bounded(consistency_score),
            detector_agreement=self._bounded(detector_agreement),
        )

    def _record_check(
        self, passed_checks: list[str], failed_checks: list[str], check: str, passed: bool
    ) -> None:
        """Append a validation check name to the correct result bucket."""
        if passed:
            passed_checks.append(check)
        else:
            failed_checks.append(check)

    def _sample_size_score(self, observation_count: int) -> float:
        """Score sample size against the configured minimum."""
        return self._threshold_score(float(observation_count), float(self.config.min_observations))

    def _threshold_score(self, value: float, threshold: float) -> float:
        """Return a bounded threshold-relative score."""
        if threshold == 0:
            return 1.0
        return self._bounded(value / threshold)

    def _fallback_relative_slope(self, pattern: Pattern) -> float:
        """Approximate relative slope for older pattern candidates without that field."""
        if pattern.net_percentage_change is None or pattern.observation_count <= 1:
            return 0.0
        return abs(pattern.net_percentage_change) / float(pattern.observation_count - 1)

    def _bounded(self, value: float) -> float:
        """Clamp numeric validation components to the [0, 1] contract."""
        return float(max(0.0, min(1.0, value)))
