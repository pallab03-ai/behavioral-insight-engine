"""Tests for deterministic feature engineering."""

from __future__ import annotations

import math

import pandas as pd
import pytest

from src.features import BehavioralFeatureEngineer, FeatureEngineeringError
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


def _frame(values: list[float], metric: str = "steps") -> pd.DataFrame:
    rows = []
    for index, value in enumerate(values, start=1):
        row = {
            "user_id": "U1",
            "date": f"2026-01-{index:02d}",
            "steps": 100.0,
            "sleep_hours": 7.0,
            "screen_time_hours": 4.0,
            "deep_work_hours": 3.0,
            "exercise_minutes": 30.0,
        }
        row[metric] = value
        rows.append(row)
    return pd.DataFrame(rows, columns=REQUIRED_COLUMNS)


def _metric_summary(values: list[float], metric: MetricName = MetricName.STEPS):
    result = BehavioralFeatureEngineer(rolling_window=3).transform(_frame(values, metric.value))
    return next(item for item in result.metric_features if item.metric == metric)


def test_rolling_average_correctness() -> None:
    summary = _metric_summary([1.0, 2.0, 3.0, 4.0])

    assert [point.rolling_mean for point in summary.points] == pytest.approx(
        [1.0, 1.5, 2.0, 3.0]
    )


def test_linear_regression_slope_correctness() -> None:
    summary = _metric_summary([1.0, 3.0, 5.0, 7.0])

    assert summary.trend_slope == pytest.approx(2.0)
    assert summary.trend_r2 == pytest.approx(1.0)


def test_variance_correctness() -> None:
    summary = _metric_summary([1.0, 2.0, 3.0])

    assert summary.variance == pytest.approx(2.0 / 3.0)
    assert summary.standard_deviation == pytest.approx(math.sqrt(2.0 / 3.0))


def test_percentage_change_correctness() -> None:
    summary = _metric_summary([100.0, 110.0, 99.0])
    changes = [point.percentage_change for point in summary.points]

    assert changes[0] is None
    assert summary.points[0].percentage_change_valid is False
    assert summary.points[0].percentage_change_reason == "first observation has no prior value"
    assert changes[1:] == pytest.approx([0.10, -0.10])
    assert [point.percentage_change_valid for point in summary.points[1:]] == [True, True]


def test_constant_data_behavior() -> None:
    summary = _metric_summary([5.0, 5.0, 5.0, 5.0])
    changes = [point.percentage_change for point in summary.points]

    assert summary.trend_slope == pytest.approx(0.0)
    assert summary.variance == pytest.approx(0.0)
    assert summary.consistency_score == pytest.approx(1.0)
    assert changes[0] is None
    assert changes[1:] == pytest.approx([0.0, 0.0, 0.0])


def test_single_observation_behavior() -> None:
    result = BehavioralFeatureEngineer(rolling_window=3).transform(_frame([42.0]))
    summary = next(item for item in result.metric_features if item.metric == MetricName.STEPS)

    assert result.summary.row_count == 1
    assert summary.observation_count == 1
    assert summary.trend_slope == pytest.approx(0.0)
    assert summary.variance == pytest.approx(0.0)
    assert summary.consistency_score == pytest.approx(1.0)
    assert summary.points[0].percentage_change is None


def test_noisy_data_behavior_is_finite_and_less_consistent_than_constant() -> None:
    noisy = _metric_summary([10.0, 100.0, 20.0, 90.0, 30.0])
    constant = _metric_summary([50.0, 50.0, 50.0, 50.0, 50.0])

    assert math.isfinite(noisy.trend_slope)
    assert noisy.variance > 0.0
    assert 0.0 <= noisy.consistency_score < constant.consistency_score


def test_missing_data_behavior() -> None:
    frame = _frame([1.0, 2.0, 3.0])
    frame.loc[1, "steps"] = None

    with pytest.raises(FeatureEngineeringError, match="missing values"):
        BehavioralFeatureEngineer().transform(frame)


def test_dataset_summary_counts_users_and_dates() -> None:
    frame = pd.concat([_frame([1.0, 2.0]), _frame([3.0, 4.0]).assign(user_id="U2")])

    result = BehavioralFeatureEngineer().transform(frame)

    assert result.summary.row_count == 4
    assert result.summary.user_count == 2
    assert result.summary.observations_per_user == {"U1": 2, "U2": 2}
    assert str(result.summary.start_date) == "2026-01-01"
    assert str(result.summary.end_date) == "2026-01-02"
