"""CSV loading and schema validation for behavioral observations."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import LoaderConfig


class LoaderValidationError(ValueError):
    """Raised when input data violates the loader contract."""


class CsvBehaviorLoader:
    """Load and validate behavioral observations from CSV input."""

    def __init__(self, config: LoaderConfig | None = None) -> None:
        """Create a CSV loader with explicit validation policy."""
        self.config = config or LoaderConfig()

    def load(self, path: Path) -> pd.DataFrame:
        """Load, validate, normalize, and sort behavioral CSV observations."""
        csv_path = Path(path)
        if not csv_path.exists():
            raise LoaderValidationError(f"input CSV does not exist: {csv_path}")
        if not csv_path.is_file():
            raise LoaderValidationError(f"input path is not a file: {csv_path}")

        try:
            frame = pd.read_csv(csv_path)
        except Exception as exc:  # pragma: no cover - pandas error types vary by parser path.
            raise LoaderValidationError(f"failed to read CSV: {exc}") from exc

        return self.validate(frame)

    def validate(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Validate and normalize an already loaded observations frame."""
        if frame.empty:
            raise LoaderValidationError("input CSV contains no observations")

        self._validate_schema(frame)

        normalized = frame.loc[:, list(self.config.required_columns)].copy()
        normalized["user_id"] = normalized["user_id"].astype("string").str.strip()
        self._validate_missing(normalized)

        normalized["date"] = self._parse_dates(normalized["date"])
        self._coerce_numeric_columns(normalized)
        self._validate_missing(normalized)
        self._validate_non_negative(normalized)
        self._validate_duplicates(normalized)

        normalized = normalized.sort_values(["user_id", "date"]).reset_index(drop=True)
        return normalized

    def _validate_schema(self, frame: pd.DataFrame) -> None:
        """Ensure all required columns are present."""
        missing = [column for column in self.config.required_columns if column not in frame.columns]
        if missing:
            raise LoaderValidationError(f"missing required columns: {', '.join(missing)}")

    def _validate_missing(self, frame: pd.DataFrame) -> None:
        """Apply the configured missing value policy."""
        if self.config.missing_value_policy != "reject":
            raise LoaderValidationError(
                f"unsupported missing value policy: {self.config.missing_value_policy}"
            )

        missing_columns = [
            column for column in self.config.required_columns if frame[column].isna().any()
        ]
        blank_user_ids = frame["user_id"].eq("").any()
        if blank_user_ids and "user_id" not in missing_columns:
            missing_columns.append("user_id")

        if missing_columns:
            raise LoaderValidationError(
                f"missing values are not allowed in columns: {', '.join(missing_columns)}"
            )

    def _parse_dates(self, series: pd.Series) -> pd.Series:
        """Parse ISO-compatible observation dates and reject invalid values."""
        parsed = pd.to_datetime(series, errors="coerce", format="mixed")
        if parsed.isna().any():
            raise LoaderValidationError("date column contains invalid dates")
        return parsed.dt.date

    def _coerce_numeric_columns(self, frame: pd.DataFrame) -> None:
        """Coerce required metric columns to numeric dtype."""
        for column in self.config.numeric_columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
            if frame[column].isna().any():
                raise LoaderValidationError(f"column {column} contains non-numeric values")

    def _validate_non_negative(self, frame: pd.DataFrame) -> None:
        """Reject negative behavioral metrics unless explicitly allowed."""
        if self.config.allow_negative_values:
            return

        negative_columns = [
            column for column in self.config.numeric_columns if (frame[column] < 0).any()
        ]
        if negative_columns:
            raise LoaderValidationError(
                f"negative values are not allowed in columns: {', '.join(negative_columns)}"
            )

    def _validate_duplicates(self, frame: pd.DataFrame) -> None:
        """Apply duplicate handling policy for user/date observations."""
        if self.config.duplicate_policy != "reject":
            raise LoaderValidationError(f"unsupported duplicate policy: {self.config.duplicate_policy}")

        duplicate_mask = frame.duplicated(subset=["user_id", "date"], keep=False)
        if duplicate_mask.any():
            duplicate_count = int(duplicate_mask.sum())
            raise LoaderValidationError(
                f"duplicate user_id/date observations are not allowed: {duplicate_count} rows"
            )
