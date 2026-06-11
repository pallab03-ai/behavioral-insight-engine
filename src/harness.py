"""Harness utilities for run metadata, traces, and report persistence."""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TypeVar
from uuid import uuid4

from src.anomalies import EnsembleAnomalyDetector
from src.confidence import ConfidenceEngine
from src.evidence import EvidenceValidationEngine
from src.features import BehavioralFeatureEngineer
from src.insights import InsightEngine
from src.loader import CsvBehaviorLoader
from src.models import (
    Abstention,
    Anomaly,
    AnomalyCandidate,
    ConfidenceScore,
    DecisionMetrics,
    DecisionRegistry,
    Evidence,
    EvidenceReference,
    Insight,
    Pattern,
    PerformanceMetrics,
    PipelineReport,
    StageResult,
    TraceRecord,
    TraceStatus,
)
from src.patterns import BehavioralPatternDetector
from src.tracing import TraceSink


T = TypeVar("T")


class BehavioralInsightHarness:
    """Coordinate run metadata, traces, persistence, and reporting metrics."""

    def __init__(self, seed: int = 42) -> None:
        """Create a harness with deterministic seed configuration."""
        self.seed = seed
        self.run_id: str | None = None
        self.traces: list[TraceRecord] = []
        self.stage_results: list[StageResult] = []
        self._trace_sequence = 0
        self._run_started_at: float | None = None

    def run(self, input_path: Path, output_path: Path, traces_path: Path) -> PipelineReport:
        """Run the full Behavioral Insight Engine.

        The harness is the production orchestration boundary: each domain engine
        remains responsible for its own logic, while this layer records traces,
        links evidence, builds the report, and persists run artifacts.
        """
        report = self.execute(input_path)
        self.persist_report(report, output_path)
        self.persist_traces(traces_path, report.traces)
        return report

    def execute(self, input_path: Path, benchmark_name: str | None = None) -> PipelineReport:
        """Run the full Behavioral Insight Engine and return an in-memory report."""
        started_at = time.perf_counter()
        self.start_run()

        observations = self.track_stage(
            "loader",
            lambda: CsvBehaviorLoader().load(input_path),
            input_count=1,
        )
        self._set_last_trace_output_count(len(observations))

        features = self.track_stage(
            "feature_engineering",
            lambda: BehavioralFeatureEngineer().transform(observations),
            input_count=len(observations),
        )
        self._set_last_trace_output_count(len(features.metric_features))

        patterns = self.track_stage(
            "pattern_detection",
            lambda: BehavioralPatternDetector().detect(features),
            input_count=len(features.metric_features),
        )
        self._set_last_trace_output_count(len(patterns))

        anomaly_candidates = self.track_stage(
            "anomaly_detection",
            lambda: EnsembleAnomalyDetector(seed=self.seed).detect(features),
            input_count=len(features.metric_features),
        )
        self._set_last_trace_output_count(len(anomaly_candidates))

        evidence = self.track_stage(
            "evidence_materialization",
            lambda: self._materialize_evidence(patterns, anomaly_candidates),
            input_count=len(patterns) + len(anomaly_candidates),
        )
        self._set_last_trace_output_count(len(evidence))
        evidence_trace_id = self.traces[-1].trace_id
        for item in evidence:
            item.trace_id = evidence_trace_id

        candidates: list[Pattern | AnomalyCandidate] = [*patterns, *anomaly_candidates]
        validator = EvidenceValidationEngine()
        validations = self.track_stage(
            "evidence_validation",
            lambda: validator.validate_all(candidates),
            input_count=len(candidates),
        )
        self._set_last_trace_output_count(len(validations))

        insight_engine = InsightEngine(trace_id="decision_generation")
        confidence_engine = ConfidenceEngine()
        confidence_scores = self.track_stage(
            "confidence_scoring",
            lambda: [
                confidence_engine.score(
                    insight_engine.decision_id_for_candidate(validation.candidate_id),
                    validation,
                )
                for validation in validations
            ],
            input_count=len(validations),
        )
        self._set_last_trace_output_count(len(confidence_scores))

        decisions = self.track_stage(
            "decision_generation",
            lambda: insight_engine.generate(
                patterns,
                anomaly_candidates,
                validations,
                confidence_scores,
            ),
            input_count=len(candidates),
        )
        decision_count = (
            len(decisions.insights) + len(decisions.anomalies) + len(decisions.abstentions)
        )
        self._set_last_trace_output_count(decision_count)

        for decision in [*decisions.insights, *decisions.anomalies, *decisions.abstentions]:
            trace = self.record_decision_trace(
                pipeline_stage="decision",
                decision=decision,
                latency_ms=0.0,
            )
            decision.trace_id = trace.trace_id
            decisions.decision_registry.records[decision.decision_id].trace_id = trace.trace_id

        metadata: dict[str, object] = {"input_path": str(Path(input_path))}
        if benchmark_name:
            metadata["benchmark_name"] = benchmark_name

        return self.build_report(
            rows_processed=int(features.summary.row_count),
            users_processed=int(features.summary.user_count),
            insights=decisions.insights,
            anomaly_candidates=anomaly_candidates,
            anomalies=decisions.anomalies,
            abstentions=decisions.abstentions,
            evidence=evidence,
            confidence_scores=confidence_scores,
            decision_registry=decisions.decision_registry,
            runtime_seconds=max(0.0, time.perf_counter() - started_at),
            metadata=metadata,
        )

    def start_run(self, run_id: str | None = None) -> str:
        """Start a harness run and reset accumulated traces."""
        self.run_id = run_id or self.generate_run_id()
        self.traces = []
        self.stage_results = []
        self._trace_sequence = 0
        self._run_started_at = time.perf_counter()
        return self.run_id

    def generate_run_id(self) -> str:
        """Generate a unique run identifier."""
        return f"run_{uuid4().hex}"

    def generate_trace_id(self, pipeline_stage: str) -> str:
        """Generate a unique trace identifier scoped to the active run."""
        run_id = self._require_run_id()
        self._trace_sequence += 1
        normalized_stage = pipeline_stage.lower().replace(" ", "_")
        return f"{run_id}_trace_{self._trace_sequence:04d}_{normalized_stage}"

    def record_trace(
        self,
        *,
        pipeline_stage: str,
        latency_ms: float,
        status: TraceStatus = TraceStatus.SUCCESS,
        decision_id: str | None = None,
        confidence: float | None = None,
        abstention_reason: str | None = None,
        evidence_ids: Sequence[str] | None = None,
        input_count: int | None = None,
        output_count: int | None = None,
        error_message: str | None = None,
    ) -> TraceRecord:
        """Create and retain one trace record for a stage or decision."""
        trace = TraceRecord(
            run_id=self._require_run_id(),
            trace_id=self.generate_trace_id(pipeline_stage),
            pipeline_stage=pipeline_stage,
            latency_ms=latency_ms,
            status=status,
            decision_id=decision_id,
            confidence=confidence,
            abstention_reason=abstention_reason,
            evidence_ids=list(evidence_ids or []),
            input_count=input_count,
            output_count=output_count,
            error_message=error_message,
        )
        self.traces.append(trace)
        self.stage_results.append(self._stage_result_from_trace(trace))
        return trace

    def record_decision_trace(
        self,
        *,
        pipeline_stage: str,
        decision: Insight | Anomaly | Abstention,
        latency_ms: float,
    ) -> TraceRecord:
        """Create a decision trace while propagating decision audit identifiers."""
        return self.record_trace(
            pipeline_stage=pipeline_stage,
            latency_ms=latency_ms,
            status=TraceStatus.SUCCESS,
            decision_id=decision.decision_id,
            confidence=decision.confidence,
            abstention_reason=getattr(decision, "reason", None),
            evidence_ids=decision.evidence_ids,
            input_count=1,
            output_count=1,
        )

    def track_stage(
        self,
        pipeline_stage: str,
        action: Callable[[], T],
        *,
        input_count: int | None = None,
        output_count: int | None = None,
    ) -> T:
        """Run an action, measure latency, and emit a success or failure trace."""
        started_at = time.perf_counter()
        try:
            result = action()
        except Exception as exc:
            latency_ms = self._elapsed_ms(started_at)
            self.record_trace(
                pipeline_stage=pipeline_stage,
                latency_ms=latency_ms,
                status=TraceStatus.FAILURE,
                input_count=input_count,
                output_count=0,
                error_message=str(exc),
            )
            raise

        latency_ms = self._elapsed_ms(started_at)
        self.record_trace(
            pipeline_stage=pipeline_stage,
            latency_ms=latency_ms,
            status=TraceStatus.SUCCESS,
            input_count=input_count,
            output_count=output_count,
        )
        return result

    def persist_traces(self, traces_path: Path, traces: Sequence[TraceRecord] | None = None) -> None:
        """Persist traces as parseable JSONL."""
        TraceSink(traces_path).write_all(traces or self.traces)

    def persist_report(self, report: PipelineReport, output_path: Path) -> None:
        """Persist a pipeline report as deterministic JSON."""
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = report.model_dump(mode="json")
        path.write_text(
            json.dumps(payload, sort_keys=True, indent=2),
            encoding="utf-8",
        )

    def build_report(
        self,
        *,
        rows_processed: int,
        users_processed: int,
        insights: Sequence[Insight] | None = None,
        anomaly_candidates: Sequence[AnomalyCandidate] | None = None,
        anomalies: Sequence[Anomaly] | None = None,
        abstentions: Sequence[Abstention] | None = None,
        evidence: Sequence[Evidence] | None = None,
        confidence_scores: Sequence[ConfidenceScore] | None = None,
        decision_registry: DecisionRegistry | None = None,
        runtime_seconds: float | None = None,
        metadata: dict[str, object] | None = None,
    ) -> PipelineReport:
        """Assemble a report from already-produced outputs and harness metadata."""
        insight_list = list(insights or [])
        anomaly_candidate_list = list(anomaly_candidates or [])
        anomaly_list = list(anomalies or [])
        abstention_list = list(abstentions or [])
        performance = self.build_performance_metrics(
            rows_processed=rows_processed,
            users_processed=users_processed,
            insights=insight_list,
            anomalies=anomaly_list,
            abstentions=abstention_list,
            runtime_seconds=runtime_seconds,
        )
        decision_metrics = self.build_decision_metrics(
            total_candidates=(
                len(insight_list) + len(anomaly_candidate_list) + len(abstention_list)
            ),
            insights=insight_list,
            anomalies=anomaly_list,
            abstentions=abstention_list,
        )
        return PipelineReport(
            run_id=self._require_run_id(),
            seed=self.seed,
            insights=insight_list,
            anomaly_candidates=anomaly_candidate_list,
            anomalies=anomaly_list,
            abstentions=abstention_list,
            evidence=list(evidence or []),
            confidence_scores=list(confidence_scores or []),
            traces=list(self.traces),
            stage_results=list(self.stage_results),
            decision_registry=decision_registry or DecisionRegistry(),
            decision_metrics=decision_metrics,
            performance=performance,
            metadata={
                "run_id": self._require_run_id(),
                "seed": self.seed,
                **(metadata or {}),
            },
        )

    def build_performance_metrics(
        self,
        *,
        rows_processed: int,
        users_processed: int,
        insights: Sequence[Insight],
        anomalies: Sequence[Anomaly],
        abstentions: Sequence[Abstention],
        runtime_seconds: float | None = None,
    ) -> PerformanceMetrics:
        """Calculate run-level performance metrics."""
        if runtime_seconds is None:
            if self._run_started_at is None:
                runtime_seconds = 0.0
            else:
                runtime_seconds = max(0.0, time.perf_counter() - self._run_started_at)
        return PerformanceMetrics(
            runtime_seconds=runtime_seconds,
            rows_processed=rows_processed,
            users_processed=users_processed,
            insights_generated=len(insights),
            abstentions_generated=len(abstentions),
            anomalies_detected=len(anomalies),
        )

    def build_decision_metrics(
        self,
        *,
        total_candidates: int,
        insights: Sequence[Insight],
        anomalies: Sequence[Anomaly],
        abstentions: Sequence[Abstention],
    ) -> DecisionMetrics:
        """Calculate decision volume metrics from finalized reporting outputs."""
        return DecisionMetrics(
            total_candidates=total_candidates,
            total_validated=len(insights) + len(anomalies),
            total_abstained=len(abstentions),
            total_insights=len(insights),
            total_anomalies=len(anomalies),
        )

    def _materialize_evidence(
        self,
        patterns: Sequence[Pattern],
        anomaly_candidates: Sequence[AnomalyCandidate],
    ) -> list[Evidence]:
        """Create auditable evidence records for every detected candidate."""
        evidence: list[Evidence] = []
        for pattern in patterns:
            evidence_id = f"ev_{pattern.pattern_id}"
            pattern.evidence_ids = [evidence_id]
            evidence.append(
                Evidence(
                    evidence_id=evidence_id,
                    user_id=pattern.user_id,
                    metric=pattern.metric,
                    summary=pattern.reason,
                    references=[
                        EvidenceReference(
                            user_id=pattern.user_id,
                            metric=pattern.metric,
                            start_date=pattern.start_date,
                            end_date=pattern.end_date,
                        )
                    ],
                    statistics={
                        "observation_count": float(pattern.observation_count),
                        "trend_slope": pattern.trend_slope,
                        "trend_r2": pattern.trend_r2,
                        "strength": pattern.strength,
                    },
                    detector_name="pattern_detection",
                )
            )

        for anomaly in anomaly_candidates:
            evidence_id = f"ev_{anomaly.anomaly_id}"
            evidence.append(
                Evidence(
                    evidence_id=evidence_id,
                    user_id=anomaly.user_id,
                    metric=anomaly.metric,
                    summary=anomaly.root_cause_reason,
                    references=[
                        EvidenceReference(
                            user_id=anomaly.user_id,
                            metric=anomaly.metric,
                            start_date=anomaly.timestamp,
                            end_date=anomaly.timestamp,
                        )
                    ],
                    statistics={
                        "observation_count": float(anomaly.observation_count),
                        "detector_agreement": anomaly.detector_agreement,
                        "severity": anomaly.severity,
                        "repeatability_score": anomaly.repeatability_score,
                    },
                    detector_name="anomaly_ensemble",
                )
            )
        return evidence

    def _set_last_trace_output_count(self, output_count: int) -> None:
        """Update trace and mirrored stage output count after a stage returns."""
        if not self.traces:
            return
        self.traces[-1].output_count = output_count
        self.stage_results[-1].output_count = output_count

    def _stage_result_from_trace(self, trace: TraceRecord) -> StageResult:
        """Mirror trace-level stage metadata in the report stage summary."""
        return StageResult(
            stage_name=trace.pipeline_stage,
            trace_id=trace.trace_id,
            status=trace.status,
            input_count=trace.input_count or 0,
            output_count=trace.output_count or 0,
            latency_ms=trace.latency_ms,
            error_message=trace.error_message,
        )

    def _elapsed_ms(self, started_at: float) -> float:
        """Return non-negative elapsed milliseconds from a perf-counter timestamp."""
        return max(0.0, (time.perf_counter() - started_at) * 1000.0)

    def _require_run_id(self) -> str:
        """Return the active run ID, starting a run lazily if needed."""
        if self.run_id is None:
            return self.start_run()
        return self.run_id
