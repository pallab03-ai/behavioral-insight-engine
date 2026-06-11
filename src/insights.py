"""Deterministic decision generation for validated findings."""

from __future__ import annotations

from collections.abc import Iterable

from src.config import DEFAULT_CONFIG, EngineConfig
from src.models import (
    Abstention,
    Anomaly,
    AnomalyCandidate,
    CandidateType,
    CandidateValidationResult,
    ConfidenceScore,
    DecisionGenerationResult,
    DecisionRecord,
    DecisionRegistry,
    DecisionState,
    DecisionType,
    DetectorOutput,
    Insight,
    Pattern,
    ValidationStatus,
)


class DecisionGenerationError(ValueError):
    """Raised when decision inputs cannot be linked into an auditable output."""


class InsightEngine:
    """Generate finalized decisions from validated candidates and confidence metadata."""

    def __init__(self, config: EngineConfig | None = None, trace_id: str = "decision_generation") -> None:
        """Create a deterministic decision engine."""
        self.config = config or DEFAULT_CONFIG
        self.trace_id = trace_id

    def generate(
        self,
        patterns: Iterable[Pattern],
        anomaly_candidates: Iterable[AnomalyCandidate],
        validations: Iterable[CandidateValidationResult],
        confidence_scores: Iterable[ConfidenceScore],
    ) -> DecisionGenerationResult:
        """Generate insights, anomalies, abstentions, and a complete registry."""
        candidates = self._candidate_map(patterns, anomaly_candidates)
        validation_map = self._validation_map(validations)
        confidence_map = self._confidence_map(confidence_scores)
        self._reject_orphaned_inputs(candidates, validation_map, confidence_map)

        registry = DecisionRegistry()
        insights: list[Insight] = []
        anomalies: list[Anomaly] = []
        abstentions: list[Abstention] = []

        for candidate_id in sorted(validation_map):
            candidate = candidates[candidate_id]
            validation = validation_map[candidate_id]
            decision_id = self.decision_id_for_candidate(candidate_id)
            confidence = confidence_map[decision_id]
            evidence_ids = self._evidence_ids(candidate)

            if self._is_supported_decision(validation, confidence):
                if isinstance(candidate, Pattern):
                    decision = self._build_insight(candidate, validation, confidence, evidence_ids)
                    insights.append(decision)
                    decision_type = DecisionType.INSIGHT
                    decision_state = DecisionState.VALIDATED
                elif isinstance(candidate, AnomalyCandidate):
                    decision = self._build_anomaly(candidate, validation, confidence, evidence_ids)
                    anomalies.append(decision)
                    decision_type = DecisionType.ANOMALY
                    decision_state = DecisionState.VALIDATED
                else:  # pragma: no cover - guarded by candidate map construction.
                    raise DecisionGenerationError(f"unsupported candidate type: {type(candidate)!r}")
            else:
                decision = self._build_abstention(candidate, validation, confidence, evidence_ids)
                abstentions.append(decision)
                decision_type = DecisionType.ABSTENTION
                decision_state = DecisionState.ABSTAINED

            registry.register(
                DecisionRecord(
                    decision_id=decision.decision_id,
                    decision_type=decision_type,
                    decision_state=decision_state,
                    evidence_ids=evidence_ids,
                    validation_result=validation,
                    confidence_id=confidence.confidence_id,
                    trace_id=decision.trace_id,
                )
            )

        return DecisionGenerationResult(
            insights=insights,
            anomalies=anomalies,
            abstentions=abstentions,
            decision_registry=registry,
        )

    def decision_id_for_candidate(self, candidate_id: str) -> str:
        """Return the reproducible final decision ID for a candidate ID."""
        if not candidate_id:
            raise DecisionGenerationError("candidate_id is required")
        return f"dec_{candidate_id}"

    def _candidate_map(
        self,
        patterns: Iterable[Pattern],
        anomaly_candidates: Iterable[AnomalyCandidate],
    ) -> dict[str, Pattern | AnomalyCandidate]:
        """Map all candidates by their pre-decision IDs."""
        candidates: dict[str, Pattern | AnomalyCandidate] = {}
        for pattern in patterns:
            self._insert_candidate(candidates, pattern.pattern_id, pattern)
        for anomaly in anomaly_candidates:
            self._insert_candidate(candidates, anomaly.anomaly_id, anomaly)
        return candidates

    def _insert_candidate(
        self,
        candidates: dict[str, Pattern | AnomalyCandidate],
        candidate_id: str,
        candidate: Pattern | AnomalyCandidate,
    ) -> None:
        """Insert a candidate while rejecting duplicate IDs."""
        if candidate_id in candidates:
            raise DecisionGenerationError(f"duplicate candidate_id: {candidate_id}")
        candidates[candidate_id] = candidate

    def _validation_map(
        self, validations: Iterable[CandidateValidationResult]
    ) -> dict[str, CandidateValidationResult]:
        """Map validation results by candidate ID."""
        mapped: dict[str, CandidateValidationResult] = {}
        for validation in validations:
            if validation.candidate_id in mapped:
                raise DecisionGenerationError(f"duplicate validation for {validation.candidate_id}")
            mapped[validation.candidate_id] = validation
        return mapped

    def _confidence_map(
        self, confidence_scores: Iterable[ConfidenceScore]
    ) -> dict[str, ConfidenceScore]:
        """Map confidence scores by owner decision ID."""
        mapped: dict[str, ConfidenceScore] = {}
        for confidence in confidence_scores:
            if confidence.owner_decision_id in mapped:
                raise DecisionGenerationError(
                    f"duplicate confidence for {confidence.owner_decision_id}"
                )
            mapped[confidence.owner_decision_id] = confidence
        return mapped

    def _reject_orphaned_inputs(
        self,
        candidates: dict[str, Pattern | AnomalyCandidate],
        validations: dict[str, CandidateValidationResult],
        confidences: dict[str, ConfidenceScore],
    ) -> None:
        """Reject missing or extra linkage before decisions are emitted."""
        candidate_ids = set(candidates)
        validation_ids = set(validations)
        if candidate_ids != validation_ids:
            missing = sorted(candidate_ids - validation_ids)
            orphaned = sorted(validation_ids - candidate_ids)
            raise DecisionGenerationError(
                f"candidate validation linkage failed; missing={missing}, orphaned={orphaned}"
            )

        required_decision_ids = {self.decision_id_for_candidate(candidate_id) for candidate_id in candidate_ids}
        confidence_owner_ids = set(confidences)
        if required_decision_ids != confidence_owner_ids:
            missing = sorted(required_decision_ids - confidence_owner_ids)
            orphaned = sorted(confidence_owner_ids - required_decision_ids)
            raise DecisionGenerationError(
                f"confidence linkage failed; missing={missing}, orphaned={orphaned}"
            )

    def _is_supported_decision(
        self, validation: CandidateValidationResult, confidence: ConfidenceScore
    ) -> bool:
        """Return whether a candidate may become a positive decision."""
        return (
            validation.passed
            and validation.status == ValidationStatus.VALID
            and confidence.score >= self.config.confidence_threshold
        )

    def _build_insight(
        self,
        pattern: Pattern,
        validation: CandidateValidationResult,
        confidence: ConfidenceScore,
        evidence_ids: list[str],
    ) -> Insight:
        """Create a finalized insight from a validated pattern."""
        return Insight(
            decision_id=self.decision_id_for_candidate(validation.candidate_id),
            decision_state=DecisionState.VALIDATED,
            statement=self._insight_statement(pattern),
            user_id=pattern.user_id,
            metric=pattern.metric,
            evidence_ids=evidence_ids,
            confidence_id=confidence.confidence_id,
            confidence=confidence.score,
            confidence_band=confidence.confidence_band,
            supporting_evidence_references=evidence_ids,
            trace_id=pattern.trace_id or self.trace_id,
        )

    def _build_anomaly(
        self,
        anomaly: AnomalyCandidate,
        validation: CandidateValidationResult,
        confidence: ConfidenceScore,
        evidence_ids: list[str],
    ) -> Anomaly:
        """Create a finalized anomaly from a validated anomaly candidate."""
        return Anomaly(
            decision_id=self.decision_id_for_candidate(validation.candidate_id),
            decision_state=DecisionState.VALIDATED,
            user_id=anomaly.user_id,
            metric=anomaly.metric,
            timestamp=anomaly.timestamp,
            expected_behavior=anomaly.expected_behavior,
            observed_behavior=anomaly.observed_behavior,
            baseline_window="derived from candidate feature window",
            detector_outputs=[
                DetectorOutput(
                    detector_name=vote.detector_name,
                    score=vote.score,
                    flagged=vote.fired,
                    explanation=vote.reason,
                )
                for vote in anomaly.detector_votes
            ],
            detector_agreement=anomaly.detector_agreement,
            severity=anomaly.severity,
            explanation=anomaly.root_cause_reason,
            root_cause_reason=anomaly.root_cause_reason,
            evidence_ids=evidence_ids,
            confidence_id=confidence.confidence_id,
            confidence=confidence.score,
            confidence_band=confidence.confidence_band,
            trace_id=self.trace_id,
        )

    def _build_abstention(
        self,
        candidate: Pattern | AnomalyCandidate,
        validation: CandidateValidationResult,
        confidence: ConfidenceScore,
        evidence_ids: list[str],
    ) -> Abstention:
        """Create an abstention for validation failure or low confidence."""
        failed_checks = list(validation.failed_checks)
        reasons = [validation.reason]
        if confidence.score < self.config.confidence_threshold:
            failed_checks.append("confidence_threshold")
            reasons.append(
                f"confidence {confidence.score:.3f} below threshold "
                f"{self.config.confidence_threshold:.3f}"
            )
        return Abstention(
            decision_id=self.decision_id_for_candidate(validation.candidate_id),
            decision_state=DecisionState.ABSTAINED,
            user_id=getattr(candidate, "user_id", None),
            metric=getattr(candidate, "metric", None),
            reason="; ".join(reasons),
            failed_checks=failed_checks,
            evidence_ids=evidence_ids,
            confidence_id=confidence.confidence_id,
            confidence=confidence.score,
            confidence_band=confidence.confidence_band,
            trace_id=getattr(candidate, "trace_id", None) or self.trace_id,
        )

    def _evidence_ids(self, candidate: Pattern | AnomalyCandidate) -> list[str]:
        """Return candidate evidence IDs, creating a deterministic placeholder when absent."""
        if isinstance(candidate, Pattern) and candidate.evidence_ids:
            return list(candidate.evidence_ids)
        candidate_id = candidate.pattern_id if isinstance(candidate, Pattern) else candidate.anomaly_id
        return [f"ev_{candidate_id}"]

    def _insight_statement(self, pattern: Pattern) -> str:
        """Create deterministic wording for a validated pattern insight."""
        return (
            f"{pattern.metric.value} shows {pattern.direction.value} behavior "
            f"from {pattern.start_date.isoformat()} to {pattern.end_date.isoformat()}."
        )
