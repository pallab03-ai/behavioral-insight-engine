"""Tests for Phase 9 benchmark evaluation metrics."""

from __future__ import annotations

import json
from datetime import date, datetime, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.evaluator import BehavioralEvaluator, EvaluationError
from src.models import (
    Abstention,
    Anomaly,
    CandidateType,
    CandidateValidationResult,
    ConfidenceBand,
    ConfidenceScore,
    DecisionRecord,
    DecisionRegistry,
    DecisionState,
    DecisionType,
    EvaluationReport,
    EvaluationRunMetadata,
    DetectorOutput,
    Evidence,
    EvidenceReference,
    Insight,
    MetricName,
    PatternCalibrationMetrics,
    PerformanceMetrics,
    PipelineReport,
    StageResult,
    ThresholdStatistics,
    TraceRecord,
    TraceStatus,
    ValidationStatus,
)


def _manifest(path: Path) -> Path:
    benchmarks = path / "benchmarks"
    benchmarks.mkdir()
    (benchmarks / "manifest.json").write_text(
        json.dumps(
            {
                "version": "0.1.0",
                "fixtures": [
                    {
                        "file": "increasing_activity.csv",
                        "purpose": "pattern_quality",
                        "expected": "activity increase",
                    },
                    {
                        "file": "decreasing_sleep.csv",
                        "purpose": "pattern_quality",
                        "expected": "sleep decline",
                    },
                    {
                        "file": "stable_behavior.csv",
                        "purpose": "false_positive_control",
                        "expected": "few or no insights",
                    },
                    {
                        "file": "noisy_behavior.csv",
                        "purpose": "confidence_calibration",
                        "expected": "low confidence or abstention",
                    },
                    {
                        "file": "obvious_anomaly.csv",
                        "purpose": "anomaly_quality",
                        "expected": "clear anomaly",
                    },
                    {
                        "file": "change_point.csv",
                        "purpose": "change_point_detection",
                        "expected": "behavioral shift",
                    },
                    {
                        "file": "insufficient_evidence.csv",
                        "purpose": "abstention_quality",
                        "expected": "insufficient evidence abstention",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    return benchmarks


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


def _registry(*records: DecisionRecord) -> DecisionRegistry:
    registry = DecisionRegistry()
    for record in records:
        registry.register(record)
    return registry


def _decision_record(decision_id: str, decision_type: DecisionType) -> DecisionRecord:
    return DecisionRecord(
        decision_id=decision_id,
        decision_type=decision_type,
        decision_state=(
            DecisionState.ABSTAINED
            if decision_type == DecisionType.ABSTENTION
            else DecisionState.VALIDATED
        ),
        evidence_ids=[f"ev_{decision_id}"],
        validation_result=_validation(decision_id.removeprefix("dec_")),
        confidence_id=f"conf_{decision_id}",
        trace_id="trace_1",
    )


def _insight(decision_id: str = "dec_pat_1") -> Insight:
    return Insight(
        decision_id=decision_id,
        statement="steps shows increasing behavior.",
        user_id="user_1",
        metric=MetricName.STEPS,
        evidence_ids=[f"ev_{decision_id}"],
        confidence_id=f"conf_{decision_id}",
        confidence=0.9,
        confidence_band=ConfidenceBand.HIGH,
        supporting_evidence_references=[f"ev_{decision_id}"],
        trace_id="trace_1",
    )


def _abstention(decision_id: str = "dec_abs_1") -> Abstention:
    return Abstention(
        decision_id=decision_id,
        user_id="user_1",
        metric=MetricName.STEPS,
        reason="insufficient evidence",
        failed_checks=["sample_size"],
        evidence_ids=[f"ev_{decision_id}"],
        confidence_id=f"conf_{decision_id}",
        confidence=0.2,
        confidence_band=ConfidenceBand.LOW,
        trace_id="trace_1",
    )


def _anomaly(decision_id: str = "dec_anom_1") -> Anomaly:
    return Anomaly(
        decision_id=decision_id,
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
        evidence_ids=[f"ev_{decision_id}"],
        confidence_id=f"conf_{decision_id}",
        confidence=0.86,
        confidence_band=ConfidenceBand.HIGH,
        trace_id="trace_1",
    )


def _confidence(decision_id: str, score: float, band: ConfidenceBand) -> ConfidenceScore:
    return ConfidenceScore(
        confidence_id=f"conf_{decision_id}",
        owner_decision_id=decision_id,
        score=score,
        confidence_band=band,
        components={"evidence_strength": score},
        explanation="test confidence",
    )


def _trace(trace_id: str) -> TraceRecord:
    return TraceRecord(
        run_id="run_1",
        trace_id=trace_id,
        pipeline_stage="decision_generation",
        latency_ms=1.0,
        status=TraceStatus.SUCCESS,
    )


def _stage(trace_id: str) -> StageResult:
    return StageResult(
        stage_name="decision_generation",
        trace_id=trace_id,
        status=TraceStatus.SUCCESS,
        input_count=1,
        output_count=1,
        latency_ms=1.0,
    )


def _report(
    benchmark_name: str,
    *,
    insights: list[Insight] | None = None,
    anomalies: list[Anomaly] | None = None,
    abstentions: list[Abstention] | None = None,
    confidence_scores: list[ConfidenceScore] | None = None,
    registry: DecisionRegistry | None = None,
    traces: list[TraceRecord] | None = None,
    stages: list[StageResult] | None = None,
    embedded_evaluation: EvaluationReport | None = None,
) -> PipelineReport:
    insight_list = insights or []
    anomaly_list = anomalies or []
    abstention_list = abstentions or []
    if registry is None:
        registry = _registry(
            *[
                _decision_record(item.decision_id, DecisionType.INSIGHT)
                for item in insight_list
            ],
            *[
                _decision_record(item.decision_id, DecisionType.ANOMALY)
                for item in anomaly_list
            ],
            *[
                _decision_record(item.decision_id, DecisionType.ABSTENTION)
                for item in abstention_list
            ],
        )
    decision_items = [*insight_list, *anomaly_list, *abstention_list]
    if traces is None and decision_items:
        traces = [_trace("trace_1")]
    if stages is None and traces:
        stages = [_stage(trace.trace_id) for trace in traces]
    evidence = [
        Evidence(
            evidence_id=evidence_id,
            user_id=decision.user_id or "user_1",
            metric=decision.metric or MetricName.STEPS,
            summary=f"evidence for {decision.decision_id}",
            references=[
                EvidenceReference(
                    user_id=decision.user_id or "user_1",
                    metric=decision.metric or MetricName.STEPS,
                    start_date=date(2026, 1, 1),
                    end_date=date(2026, 1, 1),
                )
            ],
            trace_id=(traces or [_trace("trace_1")])[0].trace_id,
        )
        for decision in decision_items
        for evidence_id in decision.evidence_ids
    ]
    if confidence_scores is None:
        confidence_scores = [
            _confidence(decision.decision_id, decision.confidence or 0.0, decision.confidence_band)
            for decision in decision_items
            if decision.confidence_id is not None and decision.confidence_band is not None
        ]
    return PipelineReport(
        run_id=f"run_{benchmark_name}",
        seed=42,
        insights=insight_list,
        anomalies=anomaly_list,
        abstentions=abstention_list,
        evidence=evidence,
        confidence_scores=confidence_scores or [],
        traces=traces or [],
        stage_results=stages or [],
        decision_registry=registry,
        evaluation=embedded_evaluation,
        performance=PerformanceMetrics(
            runtime_seconds=0.0,
            rows_processed=10,
            users_processed=1,
            insights_generated=len(insight_list),
            abstentions_generated=len(abstention_list),
            anomalies_detected=len(anomaly_list),
        ),
        metadata={"benchmark_name": benchmark_name},
    )


def test_benchmark_manifest_parsing(tmp_path: Path) -> None:
    evaluator = BehavioralEvaluator(_manifest(tmp_path))

    specs = evaluator.load_manifest()

    assert [spec.benchmark_name for spec in specs] == [
        "increasing_activity",
        "decreasing_sleep",
        "stable_behavior",
        "noisy_behavior",
        "obvious_anomaly",
        "change_point",
        "insufficient_evidence",
    ]
    assert specs[0].expected_patterns == 1
    assert specs[4].expected_anomalies == 1
    assert specs[6].expected_abstentions == 1


def test_benchmark_manifest_missing_fixture_list_is_rejected(tmp_path: Path) -> None:
    benchmarks = tmp_path / "benchmarks"
    benchmarks.mkdir()
    (benchmarks / "manifest.json").write_text("{}", encoding="utf-8")

    with pytest.raises(EvaluationError, match="fixtures"):
        BehavioralEvaluator(benchmarks).load_manifest()


def test_single_benchmark_evaluation_populates_run_metadata_and_pattern_quality(
    tmp_path: Path,
) -> None:
    evaluator = BehavioralEvaluator(_manifest(tmp_path))
    metadata = EvaluationRunMetadata(
        evaluation_id="eval_1",
        benchmark_name="increasing_activity",
        started_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        completed_at=datetime(2026, 1, 1, 0, 0, 1, tzinfo=timezone.utc),
        runtime_seconds=1.0,
    )

    evaluation = evaluator.evaluate(
        _report("increasing_activity", insights=[_insight()]),
        run_metadata=metadata,
    )

    assert evaluation.run_metadata == metadata
    assert evaluation.benchmark_results[0].benchmark_name == "increasing_activity"
    assert evaluation.benchmark_results[0].pattern_match is True
    assert evaluation.pattern_quality == {
        "detected_patterns": 1.0,
        "expected_patterns": 1.0,
        "pattern_recall": 1.0,
    }


def test_benchmark_evaluation_aggregates_expected_behavior_metrics(tmp_path: Path) -> None:
    evaluator = BehavioralEvaluator(_manifest(tmp_path))

    evaluation = evaluator.evaluate_benchmarks(
        {
            "increasing_activity": _report("increasing_activity", insights=[_insight("dec_pat_1")]),
            "decreasing_sleep": _report("decreasing_sleep"),
            "insufficient_evidence": _report(
                "insufficient_evidence",
                abstentions=[_abstention("dec_abs_1")],
            ),
        }
    )

    assert evaluation.pattern_quality["expected_patterns"] == 2.0
    assert evaluation.pattern_quality["detected_patterns"] == 1.0
    assert evaluation.pattern_quality["pattern_recall"] == 0.5
    assert evaluation.abstention_quality["expected_abstentions"] == 2.0
    assert evaluation.abstention_quality["generated_abstentions"] == 1.0
    assert evaluation.abstention_quality["abstention_accuracy"] == 0.5


def test_confidence_distribution_and_band_metrics(tmp_path: Path) -> None:
    evaluator = BehavioralEvaluator(_manifest(tmp_path))
    insight = _insight("dec_pat_1")
    abstention = _abstention("dec_abs_1")

    evaluation = evaluator.evaluate(
        _report(
            "increasing_activity",
            insights=[insight],
            abstentions=[abstention],
            confidence_scores=[
                _confidence("dec_pat_1", 0.9, ConfidenceBand.HIGH),
                _confidence("dec_abs_1", 0.3, ConfidenceBand.LOW),
            ],
        )
    )

    assert evaluation.confidence_calibration["confidence_count"] == 2.0
    assert evaluation.confidence_calibration["confidence_mean"] == 0.6
    assert evaluation.confidence_calibration["confidence_min"] == 0.3
    assert evaluation.confidence_calibration["confidence_max"] == 0.9
    assert evaluation.confidence_calibration["confidence_band_high"] == 1.0
    assert evaluation.confidence_calibration["confidence_band_low"] == 1.0
    assert evaluation.confidence_calibration["confidence_band_medium"] == 0.0
    assert evaluation.confidence_calibration["confidence_consistency"] == pytest.approx(0.7)


def test_anomaly_quality_metrics(tmp_path: Path) -> None:
    evaluator = BehavioralEvaluator(_manifest(tmp_path))

    evaluation = evaluator.evaluate(
        _report("obvious_anomaly", anomalies=[_anomaly("dec_anom_1")])
    )

    assert evaluation.benchmark_results[0].anomaly_match is True
    assert evaluation.anomaly_quality == {
        "detected_anomalies": 1.0,
        "expected_anomalies": 1.0,
        "anomaly_recall": 1.0,
    }


def test_trace_coverage_metrics(tmp_path: Path) -> None:
    evaluator = BehavioralEvaluator(_manifest(tmp_path))

    evaluation = evaluator.evaluate(
        _report(
            "stable_behavior",
            traces=[_trace("trace_1")],
            stages=[_stage("trace_1"), _stage("trace_2")],
        )
    )

    assert evaluation.trace_coverage == {
        "emitted_traces": 1.0,
        "expected_traces": 2.0,
        "trace_coverage": 0.5,
    }


def test_registry_completeness_metrics(tmp_path: Path) -> None:
    insight = _insight("dec_pat_1")

    with pytest.raises(ValidationError, match="registered decision|registry linkage"):
        _report(
            "increasing_activity",
            insights=[insight],
            registry=DecisionRegistry(),
        )


def test_existing_pattern_calibration_metrics_are_consumed(tmp_path: Path) -> None:
    evaluator = BehavioralEvaluator(_manifest(tmp_path))
    calibration = PatternCalibrationMetrics(
        candidate_patterns_considered=4,
        candidate_patterns_rejected=1,
        rejection_reason_counts={"min_trend_r2": 1},
        threshold_statistics={
            "min_trend_r2": ThresholdStatistics(
                candidates_considered=4,
                candidates_rejected=1,
                candidates_accepted=3,
            )
        },
    )
    embedded = EvaluationReport(pattern_calibration=calibration)

    evaluation = evaluator.evaluate(
        _report(
            "increasing_activity",
            insights=[_insight("dec_pat_1")],
            embedded_evaluation=embedded,
        )
    )

    assert evaluation.pattern_calibration == calibration
