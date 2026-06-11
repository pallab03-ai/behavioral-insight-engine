"""Explainable confidence scoring for validated candidate decisions."""

from __future__ import annotations

from src.config import ConfidenceConfig, DEFAULT_CONFIG
from src.models import (
    CandidateType,
    CandidateValidationResult,
    ConfidenceBand,
    ConfidenceScore,
    ValidationStatus,
)


class ConfidenceScoringError(ValueError):
    """Raised when confidence scoring receives invalid inputs."""


class ConfidenceEngine:
    """Create deterministic confidence metadata for an owning decision."""

    def __init__(self, config: ConfidenceConfig | None = None) -> None:
        """Create a confidence engine with explicit component weights."""
        self.config = config or DEFAULT_CONFIG.confidence

    def score(self, owner_decision_id: str, validation: CandidateValidationResult) -> ConfidenceScore:
        """Return confidence metadata for a candidate-backed decision."""
        if not owner_decision_id:
            raise ConfidenceScoringError("owner_decision_id is required")
        if not isinstance(validation, CandidateValidationResult):
            raise ConfidenceScoringError("confidence scoring requires CandidateValidationResult")

        components = {
            "evidence_strength": self._bounded(validation.evidence_strength),
            "effect_size": self._bounded(validation.effect_size_score),
            "consistency": self._bounded(validation.consistency_score),
            "detector_agreement": self._detector_agreement_component(validation),
            "validation_status": self._validation_status_component(validation.status),
        }
        score = self._weighted_score(components)
        return ConfidenceScore(
            confidence_id=f"conf_{owner_decision_id}",
            owner_decision_id=owner_decision_id,
            score=score,
            confidence_band=self._confidence_band(score),
            components=components,
            explanation=(
                "confidence combines evidence strength, effect size, consistency, "
                "detector agreement, and validation status; "
                f"validation status is {validation.status.value}"
            ),
        )

    def _weighted_score(self, components: dict[str, float]) -> float:
        """Combine bounded components with normalized configured weights."""
        weights = {
            "evidence_strength": self.config.evidence_strength_weight,
            "effect_size": self.config.effect_size_weight,
            "consistency": self.config.consistency_weight,
            "detector_agreement": self.config.detector_agreement_weight,
            "validation_status": self.config.validation_status_weight,
        }
        total_weight = sum(weights.values())
        if total_weight == 0:
            raise ConfidenceScoringError("at least one confidence weight must be positive")
        weighted = sum(components[name] * weight for name, weight in weights.items())
        return self._bounded(weighted / total_weight)

    def _detector_agreement_component(self, validation: CandidateValidationResult) -> float:
        """Use detector agreement directly for anomalies and neutralize it for patterns."""
        if validation.candidate_type == CandidateType.PATTERN:
            return 1.0
        return self._bounded(validation.detector_agreement)

    def _validation_status_component(self, status: ValidationStatus) -> float:
        """Map validation outcome to confidence in making a positive decision."""
        if status == ValidationStatus.VALID:
            return 1.0
        if status == ValidationStatus.ABSTAIN:
            return 0.0
        return 0.0

    def _confidence_band(self, score: float) -> ConfidenceBand:
        """Classify a numeric confidence score into a reporting band."""
        if score < 0.40:
            return ConfidenceBand.LOW
        if score < 0.75:
            return ConfidenceBand.MEDIUM
        return ConfidenceBand.HIGH

    def _bounded(self, value: float) -> float:
        """Clamp a score to the [0, 1] confidence contract."""
        return float(max(0.0, min(1.0, value)))
