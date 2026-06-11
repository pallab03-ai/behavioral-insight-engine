"""Deterministic candidate pattern detection."""

from __future__ import annotations

from src.config import DEFAULT_CONFIG, PatternConfig
from src.models import (
    FeatureEngineeringResult,
    MetricFeatureSummary,
    MetricName,
    Pattern,
    PatternDirection,
    PatternKind,
)


class PatternDetectionError(ValueError):
    """Raised when feature outputs cannot be inspected for patterns."""


class BehavioralPatternDetector:
    """Detect candidate behavioral patterns from engineered features."""

    def __init__(self, config: PatternConfig | None = None) -> None:
        """Create a detector with explicit deterministic thresholds."""
        self.config = config or DEFAULT_CONFIG.patterns

    def detect(self, features: FeatureEngineeringResult) -> list[Pattern]:
        """Return deterministic candidate patterns from feature summaries."""
        if not isinstance(features, FeatureEngineeringResult):
            raise PatternDetectionError("pattern detection requires FeatureEngineeringResult input")

        patterns: list[Pattern] = []
        sequence = 1
        for summary in features.metric_features:
            for pattern_kind, direction in self._metric_pattern_candidates(summary):
                pattern = self._build_pattern(sequence, summary, pattern_kind, direction)
                if pattern is not None:
                    patterns.append(pattern)
                    sequence += 1

        for pattern in self._routine_consistency_patterns(sequence, features):
            patterns.append(pattern)
            sequence += 1

        return patterns

    def _metric_pattern_candidates(
        self, summary: MetricFeatureSummary
    ) -> list[tuple[PatternKind, PatternDirection]]:
        """Return possible pattern labels for a metric summary."""
        if summary.metric == MetricName.STEPS:
            return [
                (PatternKind.ACTIVITY_INCREASE, PatternDirection.INCREASING),
                (PatternKind.ACTIVITY_DECLINE, PatternDirection.DECREASING),
            ]
        if summary.metric == MetricName.SLEEP_HOURS:
            return [
                (PatternKind.SLEEP_IMPROVEMENT, PatternDirection.INCREASING),
                (PatternKind.SLEEP_DECLINE, PatternDirection.DECREASING),
            ]
        if summary.metric == MetricName.SCREEN_TIME_HOURS:
            return [
                (PatternKind.SCREEN_TIME_INCREASE, PatternDirection.INCREASING),
                (PatternKind.SCREEN_TIME_DECLINE, PatternDirection.DECREASING),
            ]
        if summary.metric == MetricName.DEEP_WORK_HOURS:
            return [
                (PatternKind.DEEP_WORK_IMPROVEMENT, PatternDirection.INCREASING),
                (PatternKind.DEEP_WORK_DECLINE, PatternDirection.DECREASING),
            ]
        return []

    def _build_pattern(
        self,
        sequence: int,
        summary: MetricFeatureSummary,
        pattern_kind: PatternKind,
        direction: PatternDirection,
    ) -> Pattern | None:
        """Build a candidate pattern if the feature summary passes thresholds."""
        if summary.observation_count < self.config.min_observations:
            return None
        if summary.trend_r2 < self.config.min_trend_r2:
            return None
        if summary.consistency_score < self.config.max_noisy_consistency:
            return None

        signed_slope = summary.trend_slope
        if direction == PatternDirection.DECREASING:
            signed_slope = -signed_slope
        if signed_slope <= 0:
            return None

        mean_abs_value = self._mean_abs_value(summary)
        relative_slope = signed_slope / mean_abs_value if mean_abs_value > 0 else 0.0
        net_change = self._net_percentage_change(summary)
        signed_net_change = net_change
        if signed_net_change is not None and direction == PatternDirection.DECREASING:
            signed_net_change = -signed_net_change

        if relative_slope < self.config.min_relative_slope:
            return None
        if signed_net_change is None or signed_net_change < self.config.min_net_percentage_change:
            return None

        strength = self._strength(
            trend_r2=summary.trend_r2,
            consistency_score=summary.consistency_score,
            relative_slope=relative_slope,
            net_change=signed_net_change,
        )
        return Pattern(
            pattern_id=f"pat_{sequence}",
            user_id=summary.user_id,
            metric=summary.metric,
            pattern_kind=pattern_kind,
            direction=direction,
            start_date=summary.points[0].date,
            end_date=summary.points[-1].date,
            observation_count=summary.observation_count,
            trend_slope=summary.trend_slope,
            relative_slope=relative_slope,
            trend_r2=summary.trend_r2,
            net_percentage_change=net_change,
            consistency_score=summary.consistency_score,
            strength=strength,
            reason=(
                f"{summary.metric.value} shows {direction.value} trend with "
                f"slope={summary.trend_slope:.4f}, r2={summary.trend_r2:.3f}, "
                f"net_change={net_change:.3f}, consistency={summary.consistency_score:.3f}"
            ),
        )

    def _routine_consistency_patterns(
        self, sequence: int, features: FeatureEngineeringResult
    ) -> list[Pattern]:
        """Detect consistency changes from first-half and second-half variability."""
        patterns: list[Pattern] = []
        current_sequence = sequence
        observed_metrics = [
            MetricName.STEPS,
            MetricName.SLEEP_HOURS,
            MetricName.SCREEN_TIME_HOURS,
            MetricName.DEEP_WORK_HOURS,
            MetricName.EXERCISE_MINUTES,
        ]
        by_user: dict[str, list[MetricFeatureSummary]] = {}
        for summary in features.metric_features:
            if summary.metric in observed_metrics:
                by_user.setdefault(summary.user_id, []).append(summary)

        for user_id, summaries in sorted(by_user.items()):
            deltas = [self._consistency_delta(summary) for summary in summaries]
            valid_deltas = [delta for delta in deltas if delta is not None]
            if len(valid_deltas) < len(observed_metrics):
                continue
            average_delta = sum(valid_deltas) / len(valid_deltas)
            if abs(average_delta) < self.config.min_consistency_delta:
                continue

            first_summary = summaries[0]
            if first_summary.observation_count < self.config.min_observations:
                continue

            if average_delta > 0:
                kind = PatternKind.ROUTINE_CONSISTENCY_IMPROVEMENT
                direction = PatternDirection.INCREASING
                reason_direction = "improved"
            else:
                kind = PatternKind.ROUTINE_CONSISTENCY_DETERIORATION
                direction = PatternDirection.DECREASING
                reason_direction = "deteriorated"

            strength = float(min(1.0, abs(average_delta)))
            patterns.append(
                Pattern(
                    pattern_id=f"pat_{current_sequence}",
                    user_id=user_id,
                    metric=MetricName.ROUTINE_CONSISTENCY,
                    pattern_kind=kind,
                    direction=direction,
                    start_date=first_summary.points[0].date,
                    end_date=first_summary.points[-1].date,
                    observation_count=first_summary.observation_count,
                    trend_slope=average_delta,
                    trend_r2=1.0,
                    net_percentage_change=average_delta,
                    consistency_score=max(0.0, min(1.0, 0.5 + average_delta / 2.0)),
                    strength=strength,
                    reason=(
                        f"routine consistency {reason_direction} across observed metrics "
                        f"with average consistency delta={average_delta:.3f}"
                    ),
                )
            )
            current_sequence += 1

        return patterns

    def _consistency_delta(self, summary: MetricFeatureSummary) -> float | None:
        """Compare second-half consistency with first-half consistency."""
        values = [point.value for point in summary.points]
        if len(values) < self.config.min_observations:
            return None
        midpoint = len(values) // 2
        first = values[:midpoint]
        second = values[midpoint:]
        if len(first) < 2 or len(second) < 2:
            return None
        return self._window_consistency(second) - self._window_consistency(first)

    def _window_consistency(self, values: list[float]) -> float:
        """Compute the same bounded consistency measure for a value window."""
        mean_value = sum(values) / len(values)
        variance = sum((value - mean_value) ** 2 for value in values) / len(values)
        stddev = variance**0.5
        if stddev == 0:
            return 1.0
        denominator = abs(mean_value) if mean_value != 0 else 1.0
        return float(1.0 / (1.0 + stddev / denominator))

    def _net_percentage_change(self, summary: MetricFeatureSummary) -> float | None:
        """Return first-to-last percentage change when explainably valid."""
        if len(summary.points) < 2:
            return None
        first = summary.points[0].value
        last = summary.points[-1].value
        if first == 0:
            return None
        return float((last - first) / abs(first))

    def _mean_abs_value(self, summary: MetricFeatureSummary) -> float:
        """Return average absolute metric value for relative slope scaling."""
        if not summary.points:
            return 0.0
        return sum(abs(point.value) for point in summary.points) / len(summary.points)

    def _strength(
        self,
        trend_r2: float,
        consistency_score: float,
        relative_slope: float,
        net_change: float,
    ) -> float:
        """Combine bounded feature signals into a candidate pattern strength."""
        slope_component = min(1.0, relative_slope / (self.config.min_relative_slope * 4.0))
        change_component = min(1.0, net_change / (self.config.min_net_percentage_change * 4.0))
        return float(
            max(
                0.0,
                min(
                    1.0,
                    0.35 * trend_r2
                    + 0.25 * consistency_score
                    + 0.20 * slope_component
                    + 0.20 * change_component,
                ),
            )
        )
