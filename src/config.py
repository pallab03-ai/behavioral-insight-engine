"""Configuration defaults for deterministic engine behavior."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from src.models import MetricName


class LoaderConfig(BaseModel):
    """CSV loader validation and normalization settings."""

    model_config = ConfigDict(extra="forbid")

    required_columns: tuple[str, ...] = (
        "user_id",
        "date",
        "steps",
        "sleep_hours",
        "screen_time_hours",
        "deep_work_hours",
        "exercise_minutes",
    )
    numeric_columns: tuple[str, ...] = (
        MetricName.STEPS.value,
        MetricName.SLEEP_HOURS.value,
        MetricName.SCREEN_TIME_HOURS.value,
        MetricName.DEEP_WORK_HOURS.value,
        MetricName.EXERCISE_MINUTES.value,
    )
    missing_value_policy: str = "reject"
    duplicate_policy: str = "reject"
    allow_negative_values: bool = False


class PatternConfig(BaseModel):
    """Thresholds for deterministic candidate pattern detection."""

    model_config = ConfigDict(extra="forbid")

    min_observations: int = Field(default=5, ge=2)
    min_trend_r2: float = Field(default=0.65, ge=0.0, le=1.0)
    min_relative_slope: float = Field(default=0.015, ge=0.0)
    min_net_percentage_change: float = Field(default=0.08, ge=0.0)
    max_noisy_consistency: float = Field(default=0.55, ge=0.0, le=1.0)
    min_consistency_delta: float = Field(default=0.10, ge=0.0, le=1.0)


class AnomalyConfig(BaseModel):
    """Configuration for deterministic anomaly candidate detection."""

    model_config = ConfigDict(extra="forbid")

    z_score_threshold: float = Field(default=3.0, gt=0.0)
    isolation_forest_contamination: float = Field(default=0.05, gt=0.0, le=0.5)
    change_point_penalty: float = Field(default=5.0, gt=0.0)
    min_observations: int = Field(default=5, ge=3)


class EvidenceValidationConfig(BaseModel):
    """Thresholds for candidate evidence validation before decisions."""

    model_config = ConfigDict(extra="forbid")

    min_observations: int = Field(default=5, ge=2)
    min_pattern_relative_slope: float = Field(default=0.015, ge=0.0)
    min_pattern_percentage_change: float = Field(default=0.08, ge=0.0)
    min_pattern_trend_r2: float = Field(default=0.65, ge=0.0, le=1.0)
    min_pattern_consistency_score: float = Field(default=0.55, ge=0.0, le=1.0)
    min_anomaly_detector_agreement: float = Field(default=1 / 3, ge=0.0, le=1.0)
    min_anomaly_severity: float = Field(default=0.50, ge=0.0, le=1.0)
    min_anomaly_repeatability_score: float = Field(default=1 / 3, ge=0.0, le=1.0)


class ConfidenceConfig(BaseModel):
    """Weights and thresholds for explainable decision confidence."""

    model_config = ConfigDict(extra="forbid")

    evidence_strength_weight: float = Field(default=0.25, ge=0.0, le=1.0)
    effect_size_weight: float = Field(default=0.25, ge=0.0, le=1.0)
    consistency_weight: float = Field(default=0.25, ge=0.0, le=1.0)
    detector_agreement_weight: float = Field(default=0.15, ge=0.0, le=1.0)
    validation_status_weight: float = Field(default=0.10, ge=0.0, le=1.0)


class EngineConfig(BaseModel):
    """Top-level deterministic engine settings."""

    model_config = ConfigDict(extra="forbid")

    seed: int = 42
    min_sample_size: int = Field(default=5, ge=2)
    confidence_threshold: float = Field(default=0.65, ge=0.0, le=1.0)
    rolling_window: int = Field(default=3, ge=1)
    loader: LoaderConfig = Field(default_factory=LoaderConfig)
    patterns: PatternConfig = Field(default_factory=PatternConfig)
    anomalies: AnomalyConfig = Field(default_factory=AnomalyConfig)
    evidence_validation: EvidenceValidationConfig = Field(default_factory=EvidenceValidationConfig)
    confidence: ConfidenceConfig = Field(default_factory=ConfidenceConfig)


DEFAULT_CONFIG = EngineConfig()
