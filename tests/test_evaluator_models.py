"""Tests for evaluator-facing audit models."""

from __future__ import annotations

from datetime import date, datetime, timezone

import pytest
from pydantic import ValidationError

from src.models import (
    AnomalyCandidate,
    CandidateType,
    CandidateValidationResult,
    CliEvaluateResult,
    CliRunResult,
    ConfidenceBand,
    ConfidenceScore,
    DecisionRecord,
    DecisionRegistry,
    DecisionState,
    DecisionType,
    DecisionMetrics,
    DetectorVote,
    Evidence,
    EvidenceReference,
    EvaluationReport,
    EvaluationRunMetadata,
    Insight,
    MetricName,
    PatternCalibrationMetrics,
    PipelineExecutionSummary,
    PerformanceMetrics,
    PipelineReport,
    ThresholdStatistics,
    TraceRecord,
    TraceStatus,
    ValidationStatus,
)


def test_cli_run_result_serializes_execution_paths() -> None:
    result = CliRunResult(
        run_id="run_1",
        report_path="report.json",
        traces_path="traces.jsonl",
        runtime_seconds=2.5,
    )

    assert result.model_dump() == {
        "run_id": "run_1",
        "report_path": "report.json",
        "traces_path": "traces.jsonl",
        "runtime_seconds": 2.5,
    }


def test_cli_run_result_rejects_negative_runtime() -> None:
    with pytest.raises(ValidationError):
        CliRunResult(
            run_id="run_1",
            report_path="report.json",
            traces_path="traces.jsonl",
            runtime_seconds=-0.1,
        )


def test_cli_run_result_rejects_empty_paths() -> None:
    with pytest.raises(ValidationError, match="non-empty"):
        CliRunResult(
            run_id="run_1",
            report_path=" ",
            traces_path="traces.jsonl",
            runtime_seconds=0.0,
        )


def test_cli_evaluate_result_has_no_trace_path() -> None:
    result = CliEvaluateResult(
        run_id="eval_1",
        report_path="benchmark_report.json",
        runtime_seconds=2.5,
    )

    assert result.model_dump() == {
        "run_id": "eval_1",
        "report_path": "benchmark_report.json",
        "runtime_seconds": 2.5,
    }


def test_pipeline_execution_summary_stores_cli_counts() -> None:
    summary = PipelineExecutionSummary(
        run_id="run_1",
        rows_processed=30,
        users_processed=2,
        total_patterns=3,
        total_anomalies=1,
        total_insights=2,
        total_abstentions=1,
        runtime_seconds=4.5,
    )

    assert summary.model_dump() == {
        "run_id": "run_1",
        "rows_processed": 30,
        "users_processed": 2,
        "total_patterns": 3,
        "total_anomalies": 1,
        "total_insights": 2,
        "total_abstentions": 1,
        "runtime_seconds": 4.5,
    }


def test_pipeline_execution_summary_rejects_negative_counts() -> None:
    with pytest.raises(ValidationError):
        PipelineExecutionSummary(
            run_id="run_1",
            rows_processed=-1,
            users_processed=2,
            total_patterns=3,
            total_anomalies=1,
            total_insights=2,
            total_abstentions=1,
            runtime_seconds=4.5,
        )


def test_evaluation_run_metadata_tracks_benchmark_execution() -> None:
    metadata = EvaluationRunMetadata(
        evaluation_id="eval_1",
        benchmark_name="stable_behavior",
        started_at=datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc),
        completed_at=datetime(2026, 1, 1, 12, 0, 3, tzinfo=timezone.utc),
        runtime_seconds=3.0,
    )
    report = EvaluationReport(run_metadata=metadata)

    dumped = report.model_dump(mode="json")

    assert dumped["run_metadata"] == {
        "evaluation_id": "eval_1",
        "benchmark_name": "stable_behavior",
        "started_at": "2026-01-01T12:00:00Z",
        "completed_at": "2026-01-01T12:00:03Z",
        "runtime_seconds": 3.0,
    }


def test_evaluation_run_metadata_rejects_negative_runtime() -> None:
    with pytest.raises(ValidationError):
        EvaluationRunMetadata(
            evaluation_id="eval_1",
            benchmark_name="stable_behavior",
            started_at=datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc),
            completed_at=datetime(2026, 1, 1, 12, 0, 3, tzinfo=timezone.utc),
            runtime_seconds=-1.0,
        )


def test_decision_metrics_store_reporting_counts() -> None:
    metrics = DecisionMetrics(
        total_candidates=7,
        total_validated=4,
        total_abstained=3,
        total_insights=2,
        total_anomalies=2,
    )
    report = EvaluationReport(decision_metrics=metrics)

    dumped = report.model_dump()

    assert dumped["decision_metrics"] == {
        "total_candidates": 7,
        "total_validated": 4,
        "total_abstained": 3,
        "total_insights": 2,
        "total_anomalies": 2,
    }


def test_decision_metrics_reject_negative_counts() -> None:
    with pytest.raises(ValidationError):
        DecisionMetrics(
            total_candidates=1,
            total_validated=-1,
            total_abstained=0,
            total_insights=0,
            total_anomalies=0,
        )


def test_evaluation_report_stores_pattern_calibration_metrics() -> None:
    report = EvaluationReport(
        pattern_calibration=PatternCalibrationMetrics(
            candidate_patterns_considered=40,
            candidate_patterns_rejected=40,
            rejection_reason_counts={"min_trend_r2": 40},
            threshold_statistics={
                "min_trend_r2": ThresholdStatistics(
                    candidates_considered=40,
                    candidates_rejected=40,
                    candidates_accepted=0,
                )
            },
        )
    )

    dumped = report.model_dump()

    assert dumped["pattern_calibration"]["candidate_patterns_considered"] == 40
    assert dumped["pattern_calibration"]["candidate_patterns_rejected"] == 40
    assert dumped["pattern_calibration"]["rejection_reason_counts"] == {"min_trend_r2": 40}
    assert dumped["pattern_calibration"]["threshold_statistics"]["min_trend_r2"] == {
        "candidates_considered": 40,
        "candidates_rejected": 40,
        "candidates_accepted": 0,
    }


def test_pattern_calibration_rejects_negative_rejection_counts() -> None:
    with pytest.raises(ValidationError, match="non-negative"):
        PatternCalibrationMetrics(
            candidate_patterns_considered=1,
            candidate_patterns_rejected=1,
            rejection_reason_counts={"min_trend_r2": -1},
        )


def test_pipeline_report_keeps_anomaly_candidates_pre_decision() -> None:
    candidate = AnomalyCandidate(
        anomaly_id="anom_1",
        metric=MetricName.STEPS,
        user_id="user_1",
        timestamp=date(2026, 1, 5),
        expected_behavior="expected steps near 5000",
        observed_behavior="observed steps=12000",
        detector_votes=[
            DetectorVote(
                detector_name="z_score",
                fired=True,
                score=0.9,
                reason="value is far from baseline",
            )
        ],
        detector_agreement=1 / 3,
        severity=0.75,
        root_cause_reason="steps was above baseline",
    )

    report = PipelineReport(
        run_id="run_1",
        seed=42,
        anomaly_candidates=[candidate],
        performance=PerformanceMetrics(
            runtime_seconds=0.0,
            rows_processed=1,
            users_processed=1,
            insights_generated=0,
            abstentions_generated=0,
            anomalies_detected=0,
        ),
    )

    dumped = report.model_dump(mode="json")

    assert dumped["anomaly_candidates"][0]["anomaly_id"] == "anom_1"
    assert dumped["anomalies"] == []


def _valid_lineage_report(**overrides: object) -> dict[str, object]:
    validation = CandidateValidationResult(
        candidate_id="pat_1",
        candidate_type=CandidateType.PATTERN,
        user_id="user_1",
        metric=MetricName.STEPS,
        passed=True,
        status=ValidationStatus.VALID,
        passed_checks=["sample_size", "effect_size", "consistency"],
        failed_checks=[],
        reason="validation passed",
        evidence_strength=1.0,
        effect_size_score=1.0,
        consistency_score=1.0,
    )
    registry = DecisionRegistry()
    registry.register(
        DecisionRecord(
            decision_id="dec_pat_1",
            decision_type=DecisionType.INSIGHT,
            decision_state=DecisionState.VALIDATED,
            evidence_ids=["ev_pat_1"],
            validation_result=validation,
            confidence_id="conf_dec_pat_1",
            trace_id="trace_decision",
        )
    )
    payload: dict[str, object] = {
        "run_id": "run_1",
        "seed": 42,
        "insights": [
            Insight(
                decision_id="dec_pat_1",
                statement="steps increased.",
                user_id="user_1",
                metric=MetricName.STEPS,
                evidence_ids=["ev_pat_1"],
                confidence_id="conf_dec_pat_1",
                confidence=0.9,
                confidence_band=ConfidenceBand.HIGH,
                supporting_evidence_references=["ev_pat_1"],
                trace_id="trace_decision",
            )
        ],
        "evidence": [
            Evidence(
                evidence_id="ev_pat_1",
                user_id="user_1",
                metric=MetricName.STEPS,
                summary="steps increased",
                references=[
                    EvidenceReference(
                        user_id="user_1",
                        metric=MetricName.STEPS,
                        start_date=date(2026, 1, 1),
                        end_date=date(2026, 1, 8),
                    )
                ],
                trace_id="trace_evidence",
            )
        ],
        "confidence_scores": [
            ConfidenceScore(
                confidence_id="conf_dec_pat_1",
                owner_decision_id="dec_pat_1",
                score=0.9,
                confidence_band=ConfidenceBand.HIGH,
                components={"evidence_strength": 1.0},
                explanation="test confidence",
            )
        ],
        "traces": [
            TraceRecord(
                run_id="run_1",
                trace_id="trace_evidence",
                pipeline_stage="evidence_materialization",
                latency_ms=1.0,
                status=TraceStatus.SUCCESS,
            ),
            TraceRecord(
                run_id="run_1",
                trace_id="trace_decision",
                pipeline_stage="decision",
                latency_ms=1.0,
                status=TraceStatus.SUCCESS,
                decision_id="dec_pat_1",
                evidence_ids=["ev_pat_1"],
            ),
        ],
        "decision_registry": registry,
        "performance": PerformanceMetrics(
            runtime_seconds=0.0,
            rows_processed=8,
            users_processed=1,
            insights_generated=1,
            abstentions_generated=0,
            anomalies_detected=0,
        ),
    }
    payload.update(overrides)
    return payload


def test_pipeline_report_accepts_complete_lineage() -> None:
    report = PipelineReport(**_valid_lineage_report())

    assert report.decision_registry.records["dec_pat_1"].trace_id == "trace_decision"


def test_pipeline_report_rejects_missing_decision_evidence() -> None:
    payload = _valid_lineage_report(evidence=[])

    with pytest.raises(ValidationError, match="evidence_ids"):
        PipelineReport(**payload)


def test_pipeline_report_rejects_missing_decision_confidence() -> None:
    payload = _valid_lineage_report(confidence_scores=[])

    with pytest.raises(ValidationError, match="confidence_id"):
        PipelineReport(**payload)


def test_pipeline_report_rejects_registry_trace_orphan() -> None:
    payload = _valid_lineage_report()
    registry = payload["decision_registry"]
    assert isinstance(registry, DecisionRegistry)
    registry.records["dec_pat_1"].trace_id = "missing_trace"

    with pytest.raises(ValidationError, match="registry trace_id"):
        PipelineReport(**payload)


def test_pipeline_report_rejects_evidence_trace_orphan() -> None:
    payload = _valid_lineage_report()
    evidence = payload["evidence"]
    assert isinstance(evidence, list)
    evidence[0].trace_id = "missing_trace"

    with pytest.raises(ValidationError, match="evidence trace_id"):
        PipelineReport(**payload)
