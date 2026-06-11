"""Domain models for the Behavioral Insight Engine.

The models in this module define the public contracts between pipeline stages.
They intentionally avoid implementing detection, validation, scoring, or
orchestration logic.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class MetricName(str, Enum):
    """Supported behavioral metrics."""

    STEPS = "steps"
    SLEEP_HOURS = "sleep_hours"
    SCREEN_TIME_HOURS = "screen_time_hours"
    DEEP_WORK_HOURS = "deep_work_hours"
    EXERCISE_MINUTES = "exercise_minutes"
    ROUTINE_CONSISTENCY = "routine_consistency"


class DecisionType(str, Enum):
    """Decision types that can be registered for audit."""

    INSIGHT = "insight"
    ANOMALY = "anomaly"
    ABSTENTION = "abstention"


class DecisionState(str, Enum):
    """Lifecycle state for candidates and finalized decisions."""

    CANDIDATE = "CANDIDATE"
    VALIDATED = "VALIDATED"
    ABSTAINED = "ABSTAINED"


class ValidationStatus(str, Enum):
    """Evidence validation outcome."""

    VALID = "valid"
    INVALID = "invalid"
    ABSTAIN = "abstain"


class CandidateType(str, Enum):
    """Pre-decision candidate categories that require validation."""

    PATTERN = "pattern"
    ANOMALY = "anomaly"


class ConfidenceBand(str, Enum):
    """Human-readable confidence buckets derived from numeric score."""

    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"


class TraceStatus(str, Enum):
    """Pipeline stage execution status."""

    SUCCESS = "success"
    FAILURE = "failure"
    SKIPPED = "skipped"


class PatternDirection(str, Enum):
    """Supported pattern directions."""

    INCREASING = "increasing"
    DECREASING = "decreasing"
    STABLE = "stable"
    MIXED = "mixed"


class PatternKind(str, Enum):
    """Supported candidate pattern categories."""

    ACTIVITY_INCREASE = "activity_increase"
    ACTIVITY_DECLINE = "activity_decline"
    SLEEP_IMPROVEMENT = "sleep_improvement"
    SLEEP_DECLINE = "sleep_decline"
    SCREEN_TIME_INCREASE = "screen_time_increase"
    SCREEN_TIME_DECLINE = "screen_time_decline"
    DEEP_WORK_IMPROVEMENT = "deep_work_improvement"
    DEEP_WORK_DECLINE = "deep_work_decline"
    ROUTINE_CONSISTENCY_IMPROVEMENT = "routine_consistency_improvement"
    ROUTINE_CONSISTENCY_DETERIORATION = "routine_consistency_deterioration"


class DatasetSummary(BaseModel):
    """High-level summary of loaded behavioral observations."""

    model_config = ConfigDict(extra="forbid")

    row_count: int = Field(ge=0)
    user_count: int = Field(ge=0)
    start_date: date | None = None
    end_date: date | None = None
    metric_columns: list[MetricName]
    observations_per_user: dict[str, int] = Field(default_factory=dict)


class MetricFeaturePoint(BaseModel):
    """Per-date feature values for one user and metric."""

    model_config = ConfigDict(extra="forbid")

    date: date
    value: float
    rolling_mean: float
    weekly_average: float
    percentage_change: float | None = None
    percentage_change_valid: bool = False
    percentage_change_reason: str | None = None


class MetricFeatureSummary(BaseModel):
    """Feature summary for one user and metric."""

    model_config = ConfigDict(extra="forbid")

    user_id: str
    metric: MetricName
    observation_count: int = Field(ge=0)
    trend_slope: float
    trend_r2: float = Field(ge=0.0, le=1.0)
    variance: float = Field(ge=0.0)
    standard_deviation: float = Field(ge=0.0)
    consistency_score: float = Field(ge=0.0, le=1.0)
    points: list[MetricFeaturePoint] = Field(default_factory=list)


class FeatureEngineeringResult(BaseModel):
    """Typed output of deterministic feature engineering."""

    model_config = ConfigDict(extra="forbid")

    summary: DatasetSummary
    metric_features: list[MetricFeatureSummary] = Field(default_factory=list)


class EvidenceReference(BaseModel):
    """Pointer to source rows or date windows used as evidence."""

    model_config = ConfigDict(extra="forbid")

    user_id: str
    metric: MetricName
    start_date: date
    end_date: date
    row_indices: list[int] = Field(default_factory=list)


class Evidence(BaseModel):
    """Auditable evidence record produced before decisions are emitted."""

    model_config = ConfigDict(extra="forbid")

    evidence_id: str
    user_id: str
    metric: MetricName
    summary: str
    references: list[EvidenceReference]
    statistics: dict[str, float] = Field(default_factory=dict)
    detector_name: str | None = None
    trace_id: str | None = None

    @field_validator("references")
    @classmethod
    def require_references(cls, value: list[EvidenceReference]) -> list[EvidenceReference]:
        """Require evidence to point back to source data."""
        if not value:
            raise ValueError("evidence must include at least one reference")
        return value


class Pattern(BaseModel):
    """Candidate behavioral trend detected from validated features."""

    model_config = ConfigDict(extra="forbid")

    pattern_id: str
    decision_state: DecisionState = DecisionState.CANDIDATE
    user_id: str
    metric: MetricName
    pattern_kind: PatternKind
    direction: PatternDirection
    start_date: date
    end_date: date
    observation_count: int = Field(ge=0)
    trend_slope: float
    relative_slope: float | None = Field(default=None, ge=0.0)
    trend_r2: float = Field(ge=0.0, le=1.0)
    net_percentage_change: float | None = None
    consistency_score: float = Field(ge=0.0, le=1.0)
    strength: float = Field(ge=0.0, le=1.0)
    reason: str
    evidence_ids: list[str] = Field(default_factory=list)
    trace_id: str | None = None


class DetectorOutput(BaseModel):
    """Raw detector metadata used by anomaly decisions."""

    model_config = ConfigDict(extra="forbid")

    detector_name: str
    score: float
    flagged: bool
    explanation: str


class DetectorVote(BaseModel):
    """Detector signal contributing to an anomaly candidate."""

    model_config = ConfigDict(extra="forbid")

    detector_name: str
    fired: bool
    score: float = Field(ge=0.0, le=1.0)
    reason: str


class AnomalyCandidate(BaseModel):
    """Typed anomaly candidate emitted before evidence validation or decisions."""

    model_config = ConfigDict(extra="forbid")

    anomaly_id: str
    decision_state: DecisionState = DecisionState.CANDIDATE
    metric: MetricName
    user_id: str
    timestamp: date
    expected_behavior: str
    observed_behavior: str
    detector_votes: list[DetectorVote]
    detector_agreement: float = Field(ge=0.0, le=1.0)
    severity: float = Field(ge=0.0, le=1.0)
    observation_count: int = Field(default=0, ge=0)
    repeatability_score: float = Field(default=0.0, ge=0.0, le=1.0)
    root_cause_reason: str

    @field_validator("detector_votes")
    @classmethod
    def require_detector_votes(cls, value: list[DetectorVote]) -> list[DetectorVote]:
        """Require every anomaly candidate to be supported by at least one detector."""
        if not value:
            raise ValueError("anomaly candidate must include detector votes")
        return value


class ValidationResult(BaseModel):
    """Result of validating whether evidence is sufficient for a decision."""

    model_config = ConfigDict(extra="forbid")

    status: ValidationStatus
    passed_checks: list[str] = Field(default_factory=list)
    failed_checks: list[str] = Field(default_factory=list)
    reason: str


class CandidateValidationResult(BaseModel):
    """Validation result for a pre-decision pattern or anomaly candidate."""

    model_config = ConfigDict(extra="forbid")

    candidate_id: str
    candidate_type: CandidateType
    user_id: str | None = None
    metric: MetricName | None = None
    passed: bool
    status: ValidationStatus
    passed_checks: list[str] = Field(default_factory=list)
    failed_checks: list[str] = Field(default_factory=list)
    reason: str
    evidence_strength: float = Field(ge=0.0, le=1.0)
    effect_size_score: float = Field(ge=0.0, le=1.0)
    consistency_score: float = Field(ge=0.0, le=1.0)
    detector_agreement: float = Field(default=0.0, ge=0.0, le=1.0)


class ConfidenceScore(BaseModel):
    """Confidence metadata associated with a registered decision."""

    model_config = ConfigDict(extra="forbid")

    confidence_id: str
    owner_decision_id: str
    score: float = Field(ge=0.0, le=1.0)
    confidence_band: ConfidenceBand
    components: dict[str, float] = Field(default_factory=dict)
    explanation: str

    @field_validator("components")
    @classmethod
    def validate_component_bounds(cls, value: dict[str, float]) -> dict[str, float]:
        """Ensure confidence components are calibrated to the same range."""
        for name, score in value.items():
            if score < 0.0 or score > 1.0:
                raise ValueError(f"confidence component {name!r} must be between 0.0 and 1.0")
        return value


class DecisionRecord(BaseModel):
    """Central audit mapping for a generated system decision."""

    model_config = ConfigDict(extra="forbid")

    decision_id: str
    decision_type: DecisionType
    decision_state: DecisionState
    evidence_ids: list[str]
    validation_result: CandidateValidationResult | ValidationResult
    confidence_id: str | None = None
    trace_id: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class DecisionRegistry(BaseModel):
    """Registry of generated decisions and their audit links."""

    model_config = ConfigDict(extra="forbid")

    records: dict[str, DecisionRecord] = Field(default_factory=dict)

    def register(self, record: DecisionRecord) -> None:
        """Register a decision record by ID.

        Confidence scores are metadata and must not be registered as decisions.
        """
        if record.decision_id in self.records:
            raise ValueError(f"decision_id already registered: {record.decision_id}")
        self.records[record.decision_id] = record

    def get(self, decision_id: str) -> DecisionRecord | None:
        """Return a decision record by ID, if present."""
        return self.records.get(decision_id)


class Insight(BaseModel):
    """Evidence-backed system conclusion."""

    model_config = ConfigDict(extra="forbid")

    decision_id: str
    decision_state: DecisionState = DecisionState.VALIDATED
    statement: str
    user_id: str
    metric: MetricName
    evidence_ids: list[str]
    confidence_id: str
    confidence: float = Field(ge=0.0, le=1.0)
    confidence_band: ConfidenceBand
    supporting_evidence_references: list[str] = Field(default_factory=list)
    trace_id: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class Anomaly(BaseModel):
    """Unusual observation or behavioral shift with root-cause explanation."""

    model_config = ConfigDict(extra="forbid")

    decision_id: str
    decision_state: DecisionState = DecisionState.VALIDATED
    user_id: str
    metric: MetricName
    timestamp: date
    expected_behavior: str
    observed_behavior: str
    baseline_window: str
    detector_outputs: list[DetectorOutput]
    detector_agreement: float = Field(ge=0.0, le=1.0)
    severity: float = Field(ge=0.0, le=1.0)
    explanation: str
    root_cause_reason: str
    evidence_ids: list[str]
    confidence_id: str
    confidence: float = Field(ge=0.0, le=1.0)
    confidence_band: ConfidenceBand
    trace_id: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class Abstention(BaseModel):
    """Explicit decision not to produce a conclusion due to weak evidence."""

    model_config = ConfigDict(extra="forbid")

    decision_id: str
    decision_state: DecisionState = DecisionState.ABSTAINED
    user_id: str | None = None
    metric: MetricName | None = None
    reason: str
    failed_checks: list[str] = Field(default_factory=list)
    evidence_ids: list[str] = Field(default_factory=list)
    confidence_id: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    confidence_band: ConfidenceBand | None = None
    trace_id: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class DecisionGenerationResult(BaseModel):
    """Output bundle for deterministic decision generation."""

    model_config = ConfigDict(extra="forbid")

    insights: list[Insight] = Field(default_factory=list)
    anomalies: list[Anomaly] = Field(default_factory=list)
    abstentions: list[Abstention] = Field(default_factory=list)
    decision_registry: DecisionRegistry = Field(default_factory=DecisionRegistry)

    @model_validator(mode="after")
    def validate_registry_completeness(self) -> "DecisionGenerationResult":
        """Ensure every generated decision has exactly one registry entry."""
        decision_ids = {
            item.decision_id
            for collection in (self.insights, self.anomalies, self.abstentions)
            for item in collection
        }
        registry_ids = set(self.decision_registry.records)
        if decision_ids != registry_ids:
            missing = sorted(decision_ids - registry_ids)
            orphaned = sorted(registry_ids - decision_ids)
            raise ValueError(
                f"decision registry completeness failed; missing={missing}, orphaned={orphaned}"
            )
        return self


class TraceRecord(BaseModel):
    """Observable event emitted by a pipeline stage or decision point."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    trace_id: str
    pipeline_stage: str
    latency_ms: float = Field(ge=0.0)
    status: TraceStatus
    decision_id: str | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    abstention_reason: str | None = None
    evidence_ids: list[str] = Field(default_factory=list)
    input_count: int | None = Field(default=None, ge=0)
    output_count: int | None = Field(default=None, ge=0)
    error_message: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class StageResult(BaseModel):
    """Summary of a single pipeline stage output."""

    model_config = ConfigDict(extra="forbid")

    stage_name: str
    trace_id: str
    status: TraceStatus
    input_count: int = Field(ge=0)
    output_count: int = Field(ge=0)
    latency_ms: float = Field(ge=0.0)
    error_message: str | None = None


class PerformanceMetrics(BaseModel):
    """Run-level performance and volume metrics."""

    model_config = ConfigDict(extra="forbid")

    runtime_seconds: float = Field(ge=0.0)
    rows_processed: int = Field(ge=0)
    users_processed: int = Field(ge=0)
    insights_generated: int = Field(ge=0)
    abstentions_generated: int = Field(ge=0)
    anomalies_detected: int = Field(ge=0)


class DecisionMetrics(BaseModel):
    """Run-level decision volume metadata for reporting and evaluation."""

    model_config = ConfigDict(extra="forbid")

    total_candidates: int = Field(ge=0)
    total_validated: int = Field(ge=0)
    total_abstained: int = Field(ge=0)
    total_insights: int = Field(ge=0)
    total_anomalies: int = Field(ge=0)


class PipelineExecutionSummary(BaseModel):
    """High-level pipeline execution summary intended for CLI output."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    rows_processed: int = Field(ge=0)
    users_processed: int = Field(ge=0)
    total_patterns: int = Field(ge=0)
    total_anomalies: int = Field(ge=0)
    total_insights: int = Field(ge=0)
    total_abstentions: int = Field(ge=0)
    runtime_seconds: float = Field(ge=0.0)


class CliRunResult(BaseModel):
    """Typed return object for CLI run execution results."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    report_path: str
    traces_path: str
    runtime_seconds: float = Field(ge=0.0)

    @field_validator("report_path", "traces_path")
    @classmethod
    def require_non_empty_path(cls, value: str) -> str:
        """Require CLI result paths to be non-empty strings."""
        if not value.strip():
            raise ValueError("path must be a non-empty string")
        return value


class CliEvaluateResult(BaseModel):
    """Typed return object for CLI benchmark evaluation results."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    report_path: str
    runtime_seconds: float = Field(ge=0.0)

    @field_validator("report_path")
    @classmethod
    def require_non_empty_path(cls, value: str) -> str:
        """Require the evaluation report path to be non-empty."""
        if not value.strip():
            raise ValueError("path must be a non-empty string")
        return value


class EvaluationRunMetadata(BaseModel):
    """Benchmark execution metadata independent from pipeline runs."""

    model_config = ConfigDict(extra="forbid")

    evaluation_id: str
    benchmark_name: str
    started_at: datetime
    completed_at: datetime
    runtime_seconds: float = Field(ge=0.0)


class ThresholdStatistics(BaseModel):
    """Candidate pattern pass/fail counts for one calibration threshold."""

    model_config = ConfigDict(extra="forbid")

    candidates_considered: int = Field(ge=0)
    candidates_rejected: int = Field(ge=0)
    candidates_accepted: int = Field(ge=0)


class PatternCalibrationMetrics(BaseModel):
    """Audit metrics explaining why candidate patterns were accepted or rejected."""

    model_config = ConfigDict(extra="forbid")

    candidate_patterns_considered: int = Field(ge=0)
    candidate_patterns_rejected: int = Field(ge=0)
    rejection_reason_counts: dict[str, int] = Field(default_factory=dict)
    threshold_statistics: dict[str, ThresholdStatistics] = Field(default_factory=dict)

    @field_validator("rejection_reason_counts")
    @classmethod
    def validate_rejection_reason_counts(cls, value: dict[str, int]) -> dict[str, int]:
        """Ensure rejection reason counts are non-negative."""
        for reason, count in value.items():
            if count < 0:
                raise ValueError(f"rejection reason {reason!r} count must be non-negative")
        return value


class BenchmarkEvaluationResult(BaseModel):
    """Per-benchmark expectation and observed-output evaluation."""

    model_config = ConfigDict(extra="forbid")

    benchmark_name: str
    file: str
    purpose: str
    expected: str
    expected_patterns: int = Field(ge=0)
    detected_patterns: int = Field(ge=0)
    expected_anomalies: int = Field(ge=0)
    detected_anomalies: int = Field(ge=0)
    expected_abstentions: int = Field(ge=0)
    generated_abstentions: int = Field(ge=0)
    pattern_match: bool
    anomaly_match: bool
    abstention_match: bool


class EvaluationReport(BaseModel):
    """Evaluation metrics for output quality and trace coverage."""

    model_config = ConfigDict(extra="forbid")

    run_metadata: EvaluationRunMetadata | None = None
    benchmark_results: list[BenchmarkEvaluationResult] = Field(default_factory=list)
    pattern_quality: dict[str, float] = Field(default_factory=dict)
    pattern_calibration: PatternCalibrationMetrics | None = None
    anomaly_quality: dict[str, float] = Field(default_factory=dict)
    confidence_calibration: dict[str, float] = Field(default_factory=dict)
    abstention_quality: dict[str, float] = Field(default_factory=dict)
    trace_coverage: dict[str, float] = Field(default_factory=dict)
    decision_registry_completeness: dict[str, float] = Field(default_factory=dict)
    decision_metrics: DecisionMetrics | None = None
    performance: PerformanceMetrics | None = None


class PipelineReport(BaseModel):
    """Final machine-readable output of a Behavioral Insight Engine run."""

    model_config = ConfigDict(extra="forbid")

    run_id: str
    seed: int
    insights: list[Insight] = Field(default_factory=list)
    anomaly_candidates: list[AnomalyCandidate] = Field(default_factory=list)
    anomalies: list[Anomaly] = Field(default_factory=list)
    abstentions: list[Abstention] = Field(default_factory=list)
    evidence: list[Evidence] = Field(default_factory=list)
    confidence_scores: list[ConfidenceScore] = Field(default_factory=list)
    traces: list[TraceRecord] = Field(default_factory=list)
    stage_results: list[StageResult] = Field(default_factory=list)
    decision_registry: DecisionRegistry = Field(default_factory=DecisionRegistry)
    evaluation: EvaluationReport | None = None
    decision_metrics: DecisionMetrics | None = None
    performance: PerformanceMetrics
    metadata: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_confidence_ownership(self) -> "PipelineReport":
        """Ensure confidence scores reference registered decisions."""
        registered_ids = set(self.decision_registry.records)
        for confidence in self.confidence_scores:
            if confidence.owner_decision_id not in registered_ids:
                raise ValueError(
                    "confidence score owner_decision_id must reference a registered decision"
                )
        return self

    @model_validator(mode="after")
    def validate_decision_lineage(self) -> "PipelineReport":
        """Ensure decisions, registry, evidence, confidence, and traces are linked."""
        decisions = [*self.insights, *self.anomalies, *self.abstentions]
        decision_ids = {decision.decision_id for decision in decisions}
        registry_ids = set(self.decision_registry.records)
        if decision_ids != registry_ids:
            missing = sorted(decision_ids - registry_ids)
            orphaned = sorted(registry_ids - decision_ids)
            raise ValueError(
                f"pipeline report registry linkage failed; missing={missing}, orphaned={orphaned}"
            )

        evidence_ids = {item.evidence_id for item in self.evidence}
        confidence_ids = {item.confidence_id for item in self.confidence_scores}
        trace_ids = {item.trace_id for item in self.traces}

        for evidence in self.evidence:
            if not evidence.trace_id or evidence.trace_id not in trace_ids:
                raise ValueError("evidence trace_id must reference an emitted trace")

        for decision in decisions:
            if decision.trace_id not in trace_ids:
                raise ValueError("decision trace_id must reference an emitted trace")
            for evidence_id in decision.evidence_ids:
                if evidence_id not in evidence_ids:
                    raise ValueError("decision evidence_ids must reference report evidence")
            confidence_id = getattr(decision, "confidence_id", None)
            if confidence_id is not None and confidence_id not in confidence_ids:
                raise ValueError("decision confidence_id must reference report confidence")

        for record in self.decision_registry.records.values():
            if record.trace_id not in trace_ids:
                raise ValueError("registry trace_id must reference an emitted trace")
            for evidence_id in record.evidence_ids:
                if evidence_id not in evidence_ids:
                    raise ValueError("registry evidence_ids must reference report evidence")
            if record.confidence_id is not None and record.confidence_id not in confidence_ids:
                raise ValueError("registry confidence_id must reference report confidence")

        return self
