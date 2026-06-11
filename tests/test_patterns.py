"""Tests for deterministic candidate pattern detection."""

from __future__ import annotations

import pandas as pd

from src.features import BehavioralFeatureEngineer
from src.models import PatternKind
from src.patterns import BehavioralPatternDetector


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


def _detect(frame: pd.DataFrame):
    features = BehavioralFeatureEngineer(rolling_window=3).transform(frame)
    return BehavioralPatternDetector().detect(features)


def _kinds(patterns):
    return {pattern.pattern_kind for pattern in patterns}


def test_increasing_activity_trend_detection() -> None:
    patterns = _detect(_frame([1000, 1200, 1400, 1600, 1800, 2000]))

    assert PatternKind.ACTIVITY_INCREASE in _kinds(patterns)


def test_decreasing_sleep_trend_detection() -> None:
    patterns = _detect(
        _frame(
            steps=[7000, 7000, 7000, 7000, 7000, 7000],
            sleep=[8.0, 7.7, 7.4, 7.1, 6.8, 6.5],
        )
    )

    assert PatternKind.SLEEP_DECLINE in _kinds(patterns)


def test_screen_time_and_deep_work_directional_patterns() -> None:
    patterns = _detect(
        _frame(
            steps=[7000, 7000, 7000, 7000, 7000, 7000],
            screen=[3.0, 3.4, 3.8, 4.2, 4.6, 5.0],
            deep_work=[5.0, 4.6, 4.2, 3.8, 3.4, 3.0],
        )
    )
    kinds = _kinds(patterns)

    assert PatternKind.SCREEN_TIME_INCREASE in kinds
    assert PatternKind.DEEP_WORK_DECLINE in kinds


def test_flat_behavior_rejection() -> None:
    patterns = _detect(_frame([7000, 7000, 7000, 7000, 7000, 7000]))

    assert not patterns


def test_noisy_behavior_rejection() -> None:
    patterns = _detect(_frame([5000, 9500, 5200, 9300, 5100, 9400]))

    assert PatternKind.ACTIVITY_INCREASE not in _kinds(patterns)
    assert PatternKind.ACTIVITY_DECLINE not in _kinds(patterns)


def test_weak_trend_rejection() -> None:
    patterns = _detect(_frame([7000, 7020, 7040, 7060, 7080, 7100]))

    assert PatternKind.ACTIVITY_INCREASE not in _kinds(patterns)


def test_consistency_improvement_detection() -> None:
    patterns = _detect(
        _frame(
            steps=[5000, 9000, 5200, 7000, 7050, 7100],
            sleep=[6.0, 8.0, 6.2, 7.0, 7.1, 7.0],
            screen=[2.0, 7.0, 2.5, 4.0, 4.1, 4.0],
            deep_work=[1.0, 5.0, 1.5, 3.0, 3.1, 3.0],
            exercise=[5.0, 80.0, 10.0, 30.0, 31.0, 30.0],
        )
    )

    assert PatternKind.ROUTINE_CONSISTENCY_IMPROVEMENT in _kinds(patterns)


def test_consistency_deterioration_detection() -> None:
    patterns = _detect(
        _frame(
            steps=[7000, 7050, 7100, 5000, 9000, 5200],
            sleep=[7.0, 7.1, 7.0, 6.0, 8.0, 6.2],
            screen=[4.0, 4.1, 4.0, 2.0, 7.0, 2.5],
            deep_work=[3.0, 3.1, 3.0, 1.0, 5.0, 1.5],
            exercise=[30.0, 31.0, 30.0, 5.0, 80.0, 10.0],
        )
    )

    assert PatternKind.ROUTINE_CONSISTENCY_DETERIORATION in _kinds(patterns)
