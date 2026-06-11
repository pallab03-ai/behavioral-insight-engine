"""Deterministic feature engineering for behavioral observations."""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from src.config import DEFAULT_CONFIG
from src.models import (
    DatasetSummary,
    FeatureEngineeringResult,
    MetricFeaturePoint,
    MetricFeatureSummary,
    MetricName,
)


class FeatureEngineeringError(ValueError):
    """Raised when observations cannot be transformed into features."""


class BehavioralFeatureEngineer:
    """Generate deterministic behavioral features from observations."""

    def __init__(self, rolling_window: int | None = None) -> None:
        """Create a feature engineer with deterministic rolling settings."""
        self.rolling_window = rolling_window or DEFAULT_CONFIG.rolling_window

    def transform(self, observations: pd.DataFrame) -> FeatureEngineeringResult:
        """Return typed, analysis-ready features without generating decisions."""
        frame = self._validate_observations(observations)
        metric_columns = [metric for metric in MetricName if metric != MetricName.ROUTINE_CONSISTENCY]
        summary = self._summarize_dataset(frame, metric_columns)
        features: list[MetricFeatureSummary] = []

        for user_id, user_frame in frame.groupby("user_id", sort=True):
            user_frame = user_frame.sort_values("date").reset_index(drop=True)
            for metric in metric_columns:
                features.append(self._build_metric_summary(str(user_id), user_frame, metric))

        return FeatureEngineeringResult(summary=summary, metric_features=features)

    def to_frame(self, result: FeatureEngineeringResult) -> pd.DataFrame:
        """Flatten typed features into a tabular representation for later stages."""
        rows: list[dict[str, object]] = []
        for metric_summary in result.metric_features:
            for point in metric_summary.points:
                rows.append(
                    {
                        "user_id": metric_summary.user_id,
                        "metric": metric_summary.metric.value,
                        "date": point.date,
                        "value": point.value,
                        "rolling_mean": point.rolling_mean,
                        "weekly_average": point.weekly_average,
                        "percentage_change": point.percentage_change,
                        "trend_slope": metric_summary.trend_slope,
                        "variance": metric_summary.variance,
                        "standard_deviation": metric_summary.standard_deviation,
                        "consistency_score": metric_summary.consistency_score,
                    }
                )
        return pd.DataFrame(rows)

    def _validate_observations(self, observations: pd.DataFrame) -> pd.DataFrame:
        """Validate the loaded observation shape required for feature engineering."""
        required_columns = [
            "user_id",
            "date",
            MetricName.STEPS.value,
            MetricName.SLEEP_HOURS.value,
            MetricName.SCREEN_TIME_HOURS.value,
            MetricName.DEEP_WORK_HOURS.value,
            MetricName.EXERCISE_MINUTES.value,
        ]
        missing_columns = [column for column in required_columns if column not in observations.columns]
        if missing_columns:
            raise FeatureEngineeringError(f"missing required columns: {', '.join(missing_columns)}")
        if observations.empty:
            raise FeatureEngineeringError("feature engineering requires at least one observation")

        frame = observations.loc[:, required_columns].copy()
        if frame.isna().any().any():
            raise FeatureEngineeringError("feature engineering input contains missing values")

        frame["date"] = pd.to_datetime(frame["date"], errors="coerce", format="mixed").dt.date
        if frame["date"].isna().any():
            raise FeatureEngineeringError("feature engineering input contains invalid dates")

        for metric in self._metric_columns():
            frame[metric.value] = pd.to_numeric(frame[metric.value], errors="coerce")
            if frame[metric.value].isna().any():
                raise FeatureEngineeringError(f"metric {metric.value} contains non-numeric values")

        return frame.sort_values(["user_id", "date"]).reset_index(drop=True)

    def _summarize_dataset(
        self, frame: pd.DataFrame, metric_columns: list[MetricName]
    ) -> DatasetSummary:
        """Create a high-level dataset summary."""
        observations_per_user = frame.groupby("user_id", sort=True).size().astype(int).to_dict()
        return DatasetSummary(
            row_count=int(len(frame)),
            user_count=int(frame["user_id"].nunique()),
            start_date=self._as_date(frame["date"].min()),
            end_date=self._as_date(frame["date"].max()),
            metric_columns=metric_columns,
            observations_per_user={str(key): int(value) for key, value in observations_per_user.items()},
        )

    def _build_metric_summary(
        self, user_id: str, user_frame: pd.DataFrame, metric: MetricName
    ) -> MetricFeatureSummary:
        """Compute deterministic features for one user and metric."""
        values = user_frame[metric.value].astype(float).to_numpy()
        dates = [self._as_date(value) for value in user_frame["date"].tolist()]
        rolling_means = (
            pd.Series(values).rolling(window=self.rolling_window, min_periods=1).mean().to_numpy()
        )
        weekly_averages = self._weekly_averages(user_frame, metric)
        percentage_changes = self._percentage_changes(values)
        percentage_change_metadata = self._percentage_change_metadata(values)
        trend_slope = self._linear_regression_slope(values)
        trend_r2 = self._linear_regression_r2(values)
        variance = float(np.var(values, ddof=0))
        standard_deviation = float(np.std(values, ddof=0))
        consistency_score = self._consistency_score(values, standard_deviation)

        points = [
            MetricFeaturePoint(
                date=point_date,
                value=float(value),
                rolling_mean=float(rolling_mean),
                weekly_average=float(weekly_average),
                percentage_change=percentage_change,
                percentage_change_valid=percentage_change_valid,
                percentage_change_reason=percentage_change_reason,
            )
            for (
                point_date,
                value,
                rolling_mean,
                weekly_average,
                percentage_change,
                percentage_change_valid,
                percentage_change_reason,
            ) in zip(
                dates,
                values,
                rolling_means,
                weekly_averages,
                percentage_changes,
                [item[0] for item in percentage_change_metadata],
                [item[1] for item in percentage_change_metadata],
                strict=True,
            )
        ]

        return MetricFeatureSummary(
            user_id=user_id,
            metric=metric,
            observation_count=len(values),
            trend_slope=trend_slope,
            trend_r2=trend_r2,
            variance=variance,
            standard_deviation=standard_deviation,
            consistency_score=consistency_score,
            points=points,
        )

    def _weekly_averages(self, user_frame: pd.DataFrame, metric: MetricName) -> list[float]:
        """Return the ISO-week average for each observation."""
        temporary = user_frame[["date", metric.value]].copy()
        parsed = pd.to_datetime(temporary["date"])
        iso = parsed.dt.isocalendar()
        temporary["iso_year"] = iso.year
        temporary["iso_week"] = iso.week
        temporary["weekly_average"] = temporary.groupby(["iso_year", "iso_week"])[metric.value].transform(
            "mean"
        )
        return [float(value) for value in temporary["weekly_average"].tolist()]

    def _linear_regression_slope(self, values: np.ndarray) -> float:
        """Compute trend slope using Linear Regression over observation index."""
        if len(values) < 2:
            return 0.0
        x = np.arange(len(values), dtype=float).reshape(-1, 1)
        model = LinearRegression()
        model.fit(x, values)
        return float(model.coef_[0])

    def _linear_regression_r2(self, values: np.ndarray) -> float:
        """Compute trend fit quality using Linear Regression R-squared."""
        if len(values) < 2:
            return 0.0
        if float(np.var(values, ddof=0)) == 0.0:
            return 1.0
        x = np.arange(len(values), dtype=float).reshape(-1, 1)
        model = LinearRegression()
        model.fit(x, values)
        return float(max(0.0, min(1.0, model.score(x, values))))

    def _percentage_changes(self, values: np.ndarray) -> list[float | None]:
        """Compute period-over-period percentage change."""
        changes: list[float | None] = [None]
        for previous, current in zip(values[:-1], values[1:], strict=True):
            if previous == 0:
                changes.append(None)
            else:
                changes.append(float((current - previous) / abs(previous)))
        return changes

    def _percentage_change_metadata(self, values: np.ndarray) -> list[tuple[bool, str | None]]:
        """Explain why each percentage change value is valid or absent."""
        metadata: list[tuple[bool, str | None]] = [(False, "first observation has no prior value")]
        for previous in values[:-1]:
            if previous == 0:
                metadata.append((False, "previous value is zero"))
            else:
                metadata.append((True, None))
        return metadata

    def _consistency_score(self, values: np.ndarray, standard_deviation: float) -> float:
        """Compute a bounded consistency score from relative variation."""
        if len(values) <= 1 or standard_deviation == 0:
            return 1.0
        mean_abs = abs(float(np.mean(values)))
        denominator = mean_abs if mean_abs > 0 else 1.0
        coefficient_of_variation = standard_deviation / denominator
        return float(1.0 / (1.0 + coefficient_of_variation))

    def _metric_columns(self) -> list[MetricName]:
        """Return observed metrics, excluding derived routine consistency."""
        return [metric for metric in MetricName if metric != MetricName.ROUTINE_CONSISTENCY]

    def _as_date(self, value: object) -> date:
        """Normalize supported date-like values to a Python date."""
        if isinstance(value, date):
            return value
        return pd.Timestamp(value).date()
