"""Tests for CSV loader validation and normalization."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.loader import CsvBehaviorLoader, LoaderValidationError


REQUIRED_COLUMNS = [
    "user_id",
    "date",
    "steps",
    "sleep_hours",
    "screen_time_hours",
    "deep_work_hours",
    "exercise_minutes",
]


def _valid_frame() -> pd.DataFrame:
    return pd.DataFrame(
        [
            ["U2", "2026-01-02", "8000", "7.1", "4.0", "3.0", "30"],
            ["U1", "2026-01-01", "7000", "7.2", "4.2", "2.5", "20"],
        ],
        columns=REQUIRED_COLUMNS,
    )


def test_load_csv_parses_dates_coerces_numbers_and_sorts(tmp_path: Path) -> None:
    csv_path = tmp_path / "observations.csv"
    _valid_frame().to_csv(csv_path, index=False)

    loaded = CsvBehaviorLoader().load(csv_path)

    assert loaded["user_id"].tolist() == ["U1", "U2"]
    assert loaded["date"].astype(str).tolist() == ["2026-01-01", "2026-01-02"]
    assert loaded["steps"].tolist() == [7000, 8000]
    assert pd.api.types.is_numeric_dtype(loaded["sleep_hours"])


def test_missing_required_column_is_rejected() -> None:
    frame = _valid_frame().drop(columns=["steps"])

    with pytest.raises(LoaderValidationError, match="missing required columns: steps"):
        CsvBehaviorLoader().validate(frame)


def test_invalid_date_is_rejected() -> None:
    frame = _valid_frame()
    frame.loc[0, "date"] = "not-a-date"

    with pytest.raises(LoaderValidationError, match="invalid dates"):
        CsvBehaviorLoader().validate(frame)


def test_iso_compatible_dates_are_accepted_and_normalized() -> None:
    frame = _valid_frame()
    frame.loc[0, "date"] = "2026/01/02"
    frame.loc[1, "date"] = "2026-01-01T00:00:00"

    loaded = CsvBehaviorLoader().validate(frame)

    assert loaded["date"].astype(str).tolist() == ["2026-01-01", "2026-01-02"]


def test_impossible_date_is_rejected() -> None:
    frame = _valid_frame()
    frame.loc[0, "date"] = "2025-99-99"

    with pytest.raises(LoaderValidationError, match="invalid dates"):
        CsvBehaviorLoader().validate(frame)


def test_non_numeric_metric_is_rejected() -> None:
    frame = _valid_frame()
    frame.loc[0, "sleep_hours"] = "a lot"

    with pytest.raises(LoaderValidationError, match="sleep_hours"):
        CsvBehaviorLoader().validate(frame)


def test_duplicate_user_date_is_rejected() -> None:
    frame = _valid_frame()
    frame.loc[1, "user_id"] = "U2"
    frame.loc[1, "date"] = "2026-01-02"

    with pytest.raises(LoaderValidationError, match="duplicate user_id/date"):
        CsvBehaviorLoader().validate(frame)


def test_missing_values_are_rejected() -> None:
    frame = _valid_frame()
    frame.loc[0, "deep_work_hours"] = None

    with pytest.raises(LoaderValidationError, match="missing values"):
        CsvBehaviorLoader().validate(frame)


def test_negative_metrics_are_rejected() -> None:
    frame = _valid_frame()
    frame.loc[0, "exercise_minutes"] = -1

    with pytest.raises(LoaderValidationError, match="negative values"):
        CsvBehaviorLoader().validate(frame)


def test_empty_input_is_rejected() -> None:
    frame = pd.DataFrame(columns=REQUIRED_COLUMNS)

    with pytest.raises(LoaderValidationError, match="no observations"):
        CsvBehaviorLoader().validate(frame)
