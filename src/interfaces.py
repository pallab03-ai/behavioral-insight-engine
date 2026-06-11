"""Shared interface definitions for pipeline stage implementations."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import pandas as pd

from src.models import (
    Abstention,
    AnomalyCandidate,
    CandidateValidationResult,
    ConfidenceScore,
    DecisionGenerationResult,
    EvaluationReport,
    FeatureEngineeringResult,
    Insight,
    Pattern,
    PipelineReport,
)


class Loader(Protocol):
    """Interface for loading validated behavioral observations."""

    def load(self, path: Path) -> pd.DataFrame:
        """Load input data from a CSV path."""
        ...


class FeatureEngineer(Protocol):
    """Interface for deterministic feature generation."""

    def transform(self, observations: pd.DataFrame) -> FeatureEngineeringResult:
        """Return typed feature summaries."""
        ...


class PatternDetector(Protocol):
    """Interface for behavioral pattern detection."""

    def detect(self, features: FeatureEngineeringResult) -> list[Pattern]:
        """Detect candidate patterns from typed feature outputs."""
        ...


class AnomalyDetector(Protocol):
    """Interface for anomaly detection."""

    def detect(self, features: FeatureEngineeringResult) -> list[AnomalyCandidate]:
        """Detect candidate anomalies from typed feature outputs."""
        ...


class EvidenceValidator(Protocol):
    """Interface for validating evidence sufficiency."""

    def validate(self, candidate: Pattern | AnomalyCandidate) -> CandidateValidationResult:
        """Validate a candidate before decision generation."""
        ...


class ConfidenceScorer(Protocol):
    """Interface for confidence metadata generation."""

    def score(self, decision_id: str, validation: CandidateValidationResult) -> ConfidenceScore:
        """Create a confidence score for a registered decision."""
        ...


class InsightGenerator(Protocol):
    """Interface for creating insights or abstentions from validated findings."""

    def generate(
        self,
        patterns: list[Pattern],
        anomaly_candidates: list[AnomalyCandidate],
        validations: list[CandidateValidationResult],
        confidence_scores: list[ConfidenceScore],
    ) -> DecisionGenerationResult:
        """Generate finalized decisions and a complete registry."""
        ...


class Evaluator(Protocol):
    """Interface for evaluating pipeline outputs."""

    def evaluate(self, report: PipelineReport) -> EvaluationReport:
        """Evaluate a completed pipeline report."""
        ...
