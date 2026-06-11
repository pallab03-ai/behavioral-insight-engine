"""Tests for Phase 8 harness reporting and trace infrastructure."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from src.harness import BehavioralInsightHarness
from src.models import (
    Abstention,
    Anomaly,
    AnomalyCandidate,
    ConfidenceBand,
    ConfidenceScore,
    CandidateValidationResult,
    CandidateType,
    DecisionRecord,
    DecisionRegistry,
    DecisionState,
    DecisionType,
    DetectorOutput,
    DetectorVote,
    Evidence,
    EvidenceReference,
    Insight,
    MetricName,
    TraceStatus,
    ValidationStatus,
)
from src.tracing import TraceSink


def _insight() -> Insight:
    return Insight(
        decision_id="dec_pat_1",
        statement="steps shows increasing behavior.",
        user_id="user_1",
        metric=MetricName.STEPS,
        evidence_ids=["ev_pat_1"],
        confidence_id="conf_dec_pat_1",
        confidence=0.91,
        confidence_band=ConfidenceBand.HIGH,
        supporting_evidence_references=["ev_pat_1"],
        trace_id="decision_generation",
    )


def _anomaly() -> Anomaly:
    return Anomaly(
        decision_id="dec_anom_1",
        user_id="user_1",
        metric=MetricName.STEPS,
        timestamp=date(2026, 1, 5),
        expected_behavior="expected steps near 5000",
        observed_behavior="observed steps=12000",
        baseline_window="derived from candidate feature window",
        detector_outputs=[
            DetectorOutput(
                detector_name="z_score",
                score=0.9,
                flagged=True,
                explanation="value is far from baseline",
            )
        ],
        detector_agreement=1.0,
        severity=0.9,
        explanation="steps was above baseline",
        root_cause_reason="steps was above baseline",
        evidence_ids=["ev_anom_1"],
        confidence_id="conf_dec_anom_1",
        confidence=0.88,
        confidence_band=ConfidenceBand.HIGH,
        trace_id="decision_generation",
    )


def _abstention() -> Abstention:
    return Abstention(
        decision_id="dec_pat_2",
        user_id="user_1",
        metric=MetricName.SLEEP_HOURS,
        reason="validation failed: consistency",
        failed_checks=["consistency"],
        evidence_ids=["ev_pat_2"],
        confidence_id="conf_dec_pat_2",
        confidence=0.31,
        confidence_band=ConfidenceBand.LOW,
        trace_id="decision_generation",
    )


def _anomaly_candidate() -> AnomalyCandidate:
    return AnomalyCandidate(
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
        detector_agreement=1.0,
        severity=0.9,
        observation_count=14,
        repeatability_score=0.9,
        root_cause_reason="steps was above baseline",
    )


def _validation(candidate_id: str) -> CandidateValidationResult:
    return CandidateValidationResult(
        candidate_id=candidate_id,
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


def _confidence(decision_id: str) -> ConfidenceScore:
    return ConfidenceScore(
        confidence_id=f"conf_{decision_id}",
        owner_decision_id=decision_id,
        score=0.9,
        confidence_band=ConfidenceBand.HIGH,
        components={"evidence_strength": 1.0},
        explanation="test confidence",
    )


def _evidence(evidence_id: str, trace_id: str) -> Evidence:
    return Evidence(
        evidence_id=evidence_id,
        user_id="user_1",
        metric=MetricName.STEPS,
        summary=f"evidence for {evidence_id}",
        references=[
            EvidenceReference(
                user_id="user_1",
                metric=MetricName.STEPS,
                start_date=date(2026, 1, 1),
                end_date=date(2026, 1, 1),
            )
        ],
        trace_id=trace_id,
    )


def _registry(trace_id: str) -> DecisionRegistry:
    registry = DecisionRegistry()
    for decision_id, decision_type in [
        ("dec_pat_1", DecisionType.INSIGHT),
        ("dec_anom_1", DecisionType.ANOMALY),
        ("dec_pat_2", DecisionType.ABSTENTION),
    ]:
        registry.register(
            DecisionRecord(
                decision_id=decision_id,
                decision_type=decision_type,
                decision_state=(
                    DecisionState.ABSTAINED
                    if decision_type == DecisionType.ABSTENTION
                    else DecisionState.VALIDATED
                ),
                evidence_ids=[
                    "ev_pat_1"
                    if decision_id == "dec_pat_1"
                    else "ev_anom_1"
                    if decision_id == "dec_anom_1"
                    else "ev_pat_2"
                ],
                validation_result=_validation(decision_id.removeprefix("dec_")),
                confidence_id=f"conf_{decision_id}",
                trace_id=trace_id,
            )
        )
    return registry


def test_trace_generation_propagates_run_id_and_unique_trace_ids() -> None:
    harness = BehavioralInsightHarness(seed=42)
    run_id = harness.start_run("run_test")

    first = harness.record_trace(
        pipeline_stage="loader",
        latency_ms=1.25,
        input_count=1,
        output_count=10,
    )
    second = harness.record_trace(
        pipeline_stage="feature_engineering",
        latency_ms=2.5,
        input_count=10,
        output_count=50,
    )

    assert first.run_id == run_id
    assert second.run_id == run_id
    assert first.trace_id != second.trace_id
    assert first.pipeline_stage == "loader"
    assert first.status == TraceStatus.SUCCESS
    assert first.latency_ms == 1.25


def test_trace_generation_propagates_decision_metadata() -> None:
    harness = BehavioralInsightHarness()
    harness.start_run("run_decision")

    trace = harness.record_decision_trace(
        pipeline_stage="decision_generation",
        decision=_abstention(),
        latency_ms=0.75,
    )

    assert trace.decision_id == "dec_pat_2"
    assert trace.confidence == 0.31
    assert trace.abstention_reason == "validation failed: consistency"
    assert trace.evidence_ids == ["ev_pat_2"]


def test_trace_persistence_writes_valid_deterministic_jsonl(tmp_path: Path) -> None:
    harness = BehavioralInsightHarness()
    harness.start_run("run_jsonl")
    harness.record_trace(pipeline_stage="loader", latency_ms=1.0, input_count=1, output_count=5)
    harness.record_trace(pipeline_stage="patterns", latency_ms=2.0, input_count=5, output_count=1)
    traces_path = tmp_path / "traces.jsonl"

    harness.persist_traces(traces_path)

    lines = traces_path.read_text(encoding="utf-8").splitlines()
    parsed = [json.loads(line) for line in lines]

    assert len(lines) == 2
    assert parsed[0]["run_id"] == "run_jsonl"
    assert parsed[0]["pipeline_stage"] == "loader"
    assert set(parsed[0]) == {
        "abstention_reason",
        "confidence",
        "created_at",
        "decision_id",
        "error_message",
        "evidence_ids",
        "input_count",
        "latency_ms",
        "output_count",
        "pipeline_stage",
        "run_id",
        "status",
        "trace_id",
    }


def test_trace_sink_appends_one_json_object_per_line(tmp_path: Path) -> None:
    harness = BehavioralInsightHarness()
    harness.start_run("run_sink")
    first = harness.record_trace(pipeline_stage="loader", latency_ms=1.0)
    second = harness.record_trace(pipeline_stage="features", latency_ms=1.0)
    traces_path = tmp_path / "traces.jsonl"

    sink = TraceSink(traces_path)
    sink.write(first)
    sink.write(second)

    parsed = [json.loads(line) for line in traces_path.read_text(encoding="utf-8").splitlines()]

    assert [item["trace_id"] for item in parsed] == [first.trace_id, second.trace_id]


def test_latency_tracking_emits_success_trace() -> None:
    harness = BehavioralInsightHarness()
    harness.start_run("run_latency")

    result = harness.track_stage(
        "loader",
        lambda: ["row_1", "row_2"],
        input_count=1,
        output_count=2,
    )

    assert result == ["row_1", "row_2"]
    assert harness.traces[0].latency_ms >= 0.0
    assert harness.traces[0].status == TraceStatus.SUCCESS
    assert harness.traces[0].input_count == 1
    assert harness.traces[0].output_count == 2


def test_latency_tracking_emits_failure_trace() -> None:
    harness = BehavioralInsightHarness()
    harness.start_run("run_failure")

    with pytest.raises(RuntimeError, match="boom"):
        harness.track_stage("loader", lambda: (_ for _ in ()).throw(RuntimeError("boom")))

    assert harness.traces[0].status == TraceStatus.FAILURE
    assert harness.traces[0].error_message == "boom"


def test_report_integration_performance_and_decision_metrics() -> None:
    harness = BehavioralInsightHarness(seed=7)
    harness.start_run("run_report")
    trace = harness.record_trace(pipeline_stage="decision_generation", latency_ms=3.0)
    insight = _insight()
    anomaly = _anomaly()
    abstention = _abstention()
    for decision in [insight, anomaly, abstention]:
        decision.trace_id = trace.trace_id

    report = harness.build_report(
        rows_processed=30,
        users_processed=2,
        insights=[insight],
        anomaly_candidates=[_anomaly_candidate()],
        anomalies=[anomaly],
        abstentions=[abstention],
        evidence=[
            _evidence("ev_pat_1", trace.trace_id),
            _evidence("ev_anom_1", trace.trace_id),
            _evidence("ev_pat_2", trace.trace_id),
        ],
        confidence_scores=[
            _confidence("dec_pat_1"),
            _confidence("dec_anom_1"),
            _confidence("dec_pat_2"),
        ],
        decision_registry=_registry(trace.trace_id),
        runtime_seconds=12.5,
    )

    assert report.run_id == "run_report"
    assert report.metadata["run_id"] == "run_report"
    assert report.seed == 7
    assert report.performance.runtime_seconds == 12.5
    assert report.performance.rows_processed == 30
    assert report.performance.users_processed == 2
    assert report.performance.insights_generated == 1
    assert report.performance.abstentions_generated == 1
    assert report.performance.anomalies_detected == 1
    assert report.decision_metrics is not None
    assert report.decision_metrics.total_candidates == 3
    assert report.decision_metrics.total_validated == 2
    assert report.decision_metrics.total_abstained == 1
    assert report.decision_metrics.total_insights == 1
    assert report.decision_metrics.total_anomalies == 1
    assert report.traces[0].trace_id == report.stage_results[0].trace_id
    assert report.insights[0].decision_id == "dec_pat_1"
    assert report.insights[0].confidence_id == "conf_dec_pat_1"
    assert report.insights[0].evidence_ids == ["ev_pat_1"]


def test_report_persistence_writes_parseable_json(tmp_path: Path) -> None:
    harness = BehavioralInsightHarness()
    harness.start_run("run_persist")
    report = harness.build_report(
        rows_processed=1,
        users_processed=1,
        runtime_seconds=0.0,
    )
    output_path = tmp_path / "report.json"

    harness.persist_report(report, output_path)

    parsed = json.loads(output_path.read_text(encoding="utf-8"))

    assert parsed["run_id"] == "run_persist"
    assert parsed["performance"]["rows_processed"] == 1
    assert parsed["decision_metrics"]["total_candidates"] == 0
