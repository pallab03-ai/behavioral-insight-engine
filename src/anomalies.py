"""Deterministic anomaly candidate detection."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import ruptures as rpt
from sklearn.ensemble import IsolationForest

from src.config import DEFAULT_CONFIG, AnomalyConfig
from src.models import (
    AnomalyCandidate,
    DetectorVote,
    FeatureEngineeringResult,
    MetricFeatureSummary,
    MetricName,
)


class AnomalyDetectionError(ValueError):
    """Raised when feature outputs cannot be inspected for anomalies."""


@dataclass(frozen=True)
class DetectorSignal:
    """Internal anomaly detector signal for one observation index."""

    detector_name: str
    index: int
    score: float
    reason: str


class ZScoreDetector:
    """Detect point anomalies from standard-deviation distance."""

    detector_name = "z_score"

    def __init__(self, threshold: float = 3.0, min_observations: int = 5) -> None:
        """Create a deterministic z-score detector."""
        self.threshold = threshold
        self.min_observations = min_observations

    def detect(self, summary: MetricFeatureSummary) -> list[DetectorSignal]:
        """Return observations whose absolute z-score exceeds the configured threshold."""
        values = self._values(summary)
        if len(values) < self.min_observations:
            return []

        mean = float(np.mean(values))
        standard_deviation = float(np.std(values, ddof=0))
        if standard_deviation == 0.0:
            return []

        signals: list[DetectorSignal] = []
        for index, value in enumerate(values):
            z_score = abs((float(value) - mean) / standard_deviation)
            if z_score >= self.threshold:
                score = min(1.0, z_score / (self.threshold * 1.5))
                signals.append(
                    DetectorSignal(
                        detector_name=self.detector_name,
                        index=index,
                        score=score,
                        reason=(
                            f"value is {z_score:.2f} standard deviations from "
                            f"{summary.metric.value} baseline"
                        ),
                    )
                )
        return signals

    def _values(self, summary: MetricFeatureSummary) -> np.ndarray:
        """Return metric values as a numeric array."""
        return np.array([point.value for point in summary.points], dtype=float)


class IsolationForestDetector:
    """Detect point anomalies with deterministic Isolation Forest."""

    detector_name = "isolation_forest"

    def __init__(
        self,
        contamination: float = 0.05,
        random_state: int = 42,
        min_observations: int = 5,
    ) -> None:
        """Create a deterministic isolation forest detector."""
        self.contamination = contamination
        self.random_state = random_state
        self.min_observations = min_observations

    def detect(self, summary: MetricFeatureSummary) -> list[DetectorSignal]:
        """Return observations isolated from the rest of the metric series."""
        values = np.array([point.value for point in summary.points], dtype=float)
        if len(values) < self.min_observations or float(np.std(values, ddof=0)) == 0.0:
            return []

        model = IsolationForest(
            contamination=self.contamination,
            random_state=self.random_state,
            n_estimators=100,
        )
        matrix = values.reshape(-1, 1)
        predictions = model.fit_predict(matrix)
        raw_scores = -model.decision_function(matrix)
        min_score = float(np.min(raw_scores))
        max_score = float(np.max(raw_scores))

        signals: list[DetectorSignal] = []
        for index, prediction in enumerate(predictions):
            if prediction != -1:
                continue
            if max_score > min_score:
                normalized = (float(raw_scores[index]) - min_score) / (max_score - min_score)
            else:
                normalized = 0.5
            signals.append(
                DetectorSignal(
                    detector_name=self.detector_name,
                    index=index,
                    score=max(0.0, min(1.0, normalized)),
                    reason=f"value was isolated by forest with contamination={self.contamination:.3f}",
                )
            )
        return signals


class ChangePointDetector:
    """Detect behavioral level shifts with ruptures."""

    detector_name = "change_point"

    def __init__(self, penalty: float = 5.0, min_observations: int = 5) -> None:
        """Create a deterministic change-point detector."""
        self.penalty = penalty
        self.min_observations = min_observations

    def detect(self, summary: MetricFeatureSummary) -> list[DetectorSignal]:
        """Return first observations after detected behavioral shifts."""
        values = np.array([point.value for point in summary.points], dtype=float)
        if len(values) < self.min_observations or float(np.std(values, ddof=0)) == 0.0:
            return []

        try:
            breakpoints = rpt.Pelt(model="l2").fit(values).predict(pen=self.penalty)
        except rpt.exceptions.BadSegmentationParameters:
            return []

        signals: list[DetectorSignal] = []
        baseline_std = float(np.std(values, ddof=0))
        for breakpoint in breakpoints:
            if breakpoint <= 0 or breakpoint >= len(values):
                continue
            left = values[:breakpoint]
            right = values[breakpoint:]
            if len(left) < 2 or len(right) < 2:
                continue
            left_mean = float(np.mean(left))
            right_mean = float(np.mean(right))
            mean_delta = abs(right_mean - left_mean)
            score = min(1.0, mean_delta / (3.0 * baseline_std)) if baseline_std else 0.0
            if score <= 0.0:
                continue
            signals.append(
                DetectorSignal(
                    detector_name=self.detector_name,
                    index=breakpoint,
                    score=score,
                    reason=(
                        f"level shifted from mean {left_mean:.3f} to {right_mean:.3f} "
                        f"at penalty={self.penalty:.3f}"
                    ),
                )
            )
        return signals


class EnsembleAnomalyDetector:
    """Detect anomaly candidates with a deterministic detector ensemble."""

    detector_count = 3

    def __init__(self, config: AnomalyConfig | None = None, seed: int = 42) -> None:
        """Create an ensemble with explicit detector thresholds."""
        self.config = config or DEFAULT_CONFIG.anomalies
        self.seed = seed
        self.detectors = [
            ZScoreDetector(
                threshold=self.config.z_score_threshold,
                min_observations=self.config.min_observations,
            ),
            IsolationForestDetector(
                contamination=self.config.isolation_forest_contamination,
                random_state=seed,
                min_observations=self.config.min_observations,
            ),
            ChangePointDetector(
                penalty=self.config.change_point_penalty,
                min_observations=self.config.min_observations,
            ),
        ]

    def detect(self, features: FeatureEngineeringResult) -> list[AnomalyCandidate]:
        """Return anomaly candidates from typed feature outputs only."""
        if not isinstance(features, FeatureEngineeringResult):
            raise AnomalyDetectionError("anomaly detection requires FeatureEngineeringResult input")

        candidates: list[AnomalyCandidate] = []
        sequence = 1
        for summary in features.metric_features:
            if summary.metric == MetricName.ROUTINE_CONSISTENCY:
                continue
            votes_by_index = self._collect_votes(summary)
            for index in sorted(votes_by_index):
                votes = votes_by_index[index]
                candidates.append(self._build_candidate(sequence, summary, index, votes))
                sequence += 1
        return candidates

    def _collect_votes(self, summary: MetricFeatureSummary) -> dict[int, list[DetectorVote]]:
        """Collect fired detector votes by observation index."""
        votes_by_index: dict[int, list[DetectorVote]] = {}
        for detector in self.detectors:
            for signal in detector.detect(summary):
                votes_by_index.setdefault(signal.index, []).append(
                    DetectorVote(
                        detector_name=signal.detector_name,
                        fired=True,
                        score=signal.score,
                        reason=signal.reason,
                    )
                )
        return votes_by_index

    def _build_candidate(
        self,
        sequence: int,
        summary: MetricFeatureSummary,
        index: int,
        votes: list[DetectorVote],
    ) -> AnomalyCandidate:
        """Build a typed anomaly candidate from detector votes."""
        point = summary.points[index]
        values = np.array([item.value for item in summary.points], dtype=float)
        mean = float(np.mean(values))
        standard_deviation = float(np.std(values, ddof=0))
        agreement = len({vote.detector_name for vote in votes}) / self.detector_count
        severity = self._severity(votes, agreement)
        direction = "above" if point.value >= mean else "below"
        detector_names = ", ".join(sorted({vote.detector_name for vote in votes}))

        return AnomalyCandidate(
            anomaly_id=f"anom_{sequence}",
            metric=summary.metric,
            user_id=summary.user_id,
            timestamp=point.date,
            expected_behavior=(
                f"expected {summary.metric.value} near {mean:.3f} "
                f"(typical range {mean - standard_deviation:.3f} to "
                f"{mean + standard_deviation:.3f})"
            ),
            observed_behavior=f"observed {summary.metric.value}={point.value:.3f}",
            detector_votes=votes,
            detector_agreement=agreement,
            severity=severity,
            observation_count=len(values),
            repeatability_score=self._repeatability_score(votes, agreement),
            root_cause_reason=(
                f"{summary.metric.value} was {direction} baseline on {point.date}; "
                f"detectors fired: {detector_names}. "
                f"{' '.join(vote.reason for vote in votes)}"
            ),
        )

    def _severity(self, votes: list[DetectorVote], detector_agreement: float) -> float:
        """Combine detector score strength with ensemble agreement."""
        strongest_vote = max((vote.score for vote in votes), default=0.0)
        return float(max(0.0, min(1.0, 0.70 * strongest_vote + 0.30 * detector_agreement)))

    def _repeatability_score(self, votes: list[DetectorVote], detector_agreement: float) -> float:
        """Estimate whether the anomaly signal is repeatable across independent detectors."""
        if not votes:
            return 0.0
        average_vote_score = sum(vote.score for vote in votes) / len(votes)
        return float(max(0.0, min(1.0, 0.60 * detector_agreement + 0.40 * average_vote_score)))
