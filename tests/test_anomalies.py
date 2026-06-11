"""Tests for deterministic anomaly candidate detection."""

from __future__ import annotations

import pandas as pd
import pytest

from src.anomalies import EnsembleAnomalyDetector
from src.config import AnomalyConfig
from src.features import BehavioralFeatureEngineer
from src.models import MetricName


REQUIRED_COLUMNS = [
    "user_id",
    "date",
    "steps",
    "sleep_hours",
    "screen_time_hours",
    "deep_work_hours",
    "exercise_minutes",
]


def _frame(
    steps: list[float],
    sleep: list[float] | None = None,
    screen: list[float] | None = None,
    deep_work: list[float] | None = None,
    exercise: list[float] | None = None,
) -> pd.DataFrame:
    count = len(steps)
    sleep = sleep or [7.0] * count
    screen = screen or [4.0] * count
    deep_work = deep_work or [3.0] * count
    exercise = exercise or [30.0] * count
    return pd.DataFrame(
        {
            "user_id": ["U1"] * count,
            "date": [f"2026-01-{index:02d}" for index in range(1, count + 1)],
            "steps": steps,
            "sleep_hours": sleep,
            "screen_time_hours": screen,
            "deep_work_hours": deep_work,
            "exercise_minutes": exercise,
        },
        columns=REQUIRED_COLUMNS,
    )


def _features(frame: pd.DataFrame):
    return BehavioralFeatureEngineer(rolling_window=3).transform(frame)


def _detect(frame: pd.DataFrame, config: AnomalyConfig | None = None, seed: int = 42):
    return EnsembleAnomalyDetector(config=config, seed=seed).detect(_features(frame))


def test_obvious_outlier_detection() -> None:
    anomalies = _detect(
        _frame([100, 102, 98, 101, 500, 99, 100, 103, 97, 101]),
        AnomalyConfig(z_score_threshold=2.0, isolation_forest_contamination=0.1),
    )

    step_anomalies = [item for item in anomalies if item.metric == MetricName.STEPS]

    assert step_anomalies
    assert any(item.timestamp.isoformat() == "2026-01-05" for item in step_anomalies)
    assert all(item.detector_votes for item in step_anomalies)


def test_no_outlier_behavior_emits_no_anomaly_candidates() -> None:
    anomalies = _detect(
        _frame(
            steps=[100.0] * 12,
            sleep=[7.0] * 12,
            screen=[4.0] * 12,
            deep_work=[3.0] * 12,
            exercise=[30.0] * 12,
        )
    )

    assert anomalies == []


def test_isolation_forest_determinism() -> None:
    frame = _frame([100, 102, 98, 101, 500, 99, 100, 103, 97, 101])
    config = AnomalyConfig(z_score_threshold=10.0, isolation_forest_contamination=0.1)

    first = _detect(frame, config=config, seed=7)
    second = _detect(frame, config=config, seed=7)

    assert [item.model_dump() for item in first] == [item.model_dump() for item in second]
    assert any(
        vote.detector_name == "isolation_forest"
        for item in first
        for vote in item.detector_votes
    )


def test_change_point_detection() -> None:
    anomalies = _detect(
        _frame([100, 101, 99, 100, 102, 200, 202, 199, 201, 203]),
        AnomalyConfig(
            z_score_threshold=10.0,
            isolation_forest_contamination=0.1,
            change_point_penalty=1.0,
        ),
    )

    assert any(
        item.timestamp.isoformat() == "2026-01-06"
        and any(vote.detector_name == "change_point" for vote in item.detector_votes)
        for item in anomalies
    )


def test_detector_agreement_scoring() -> None:
    anomalies = _detect(
        _frame([100, 102, 98, 101, 500, 99, 100, 103, 97, 101]),
        AnomalyConfig(z_score_threshold=2.0, isolation_forest_contamination=0.1),
    )
    outlier = next(item for item in anomalies if item.timestamp.isoformat() == "2026-01-05")
    detector_count = len({vote.detector_name for vote in outlier.detector_votes})

    assert outlier.detector_agreement == pytest.approx(detector_count / 3.0)
    assert 0.0 < outlier.detector_agreement <= 1.0


def test_severity_scoring_uses_vote_strength_and_agreement() -> None:
    anomalies = _detect(
        _frame([100, 102, 98, 101, 500, 99, 100, 103, 97, 101]),
        AnomalyConfig(z_score_threshold=2.0, isolation_forest_contamination=0.1),
    )
    outlier = next(item for item in anomalies if item.timestamp.isoformat() == "2026-01-05")
    strongest_vote = max(vote.score for vote in outlier.detector_votes)

    assert outlier.severity == pytest.approx(0.70 * strongest_vote + 0.30 * outlier.detector_agreement)
    assert 0.0 <= outlier.severity <= 1.0


def test_explanation_generation() -> None:
    anomalies = _detect(
        _frame([100, 102, 98, 101, 500, 99, 100, 103, 97, 101]),
        AnomalyConfig(z_score_threshold=2.0, isolation_forest_contamination=0.1),
    )
    outlier = next(item for item in anomalies if item.timestamp.isoformat() == "2026-01-05")

    assert outlier.user_id == "U1"
    assert outlier.metric == MetricName.STEPS
    assert "expected steps near" in outlier.expected_behavior
    assert "observed steps=500.000" == outlier.observed_behavior
    assert "detectors fired:" in outlier.root_cause_reason
