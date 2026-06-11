"""Integration tests for Phase 10 orchestration and CLI execution."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from src.main import evaluate_benchmarks, run_pipeline
from src.models import PipelineReport
from src.pipeline import BehavioralInsightPipeline


CSV_HEADER = (
    "user_id,date,steps,sleep_hours,screen_time_hours,deep_work_hours,exercise_minutes\n"
)


def _write_increasing_activity_csv(path: Path) -> None:
    rows = [
        f"U1,2026-01-{day:02d},{1000 + (day - 1) * 200},7.0,4.0,2.0,30"
        for day in range(1, 9)
    ]
    path.write_text(CSV_HEADER + "\n".join(rows) + "\n", encoding="utf-8")


def _decision_signature(report: PipelineReport) -> dict[str, list[tuple[object, ...]]]:
    return {
        "insights": [
            (
                item.decision_id,
                item.statement,
                item.user_id,
                item.metric.value,
                round(item.confidence, 6),
                item.evidence_ids,
            )
            for item in report.insights
        ],
        "anomalies": [
            (
                item.decision_id,
                item.user_id,
                item.metric.value,
                item.timestamp.isoformat(),
                round(item.confidence, 6),
                item.evidence_ids,
            )
            for item in report.anomalies
        ],
        "abstentions": [
            (
                item.decision_id,
                item.user_id,
                item.metric.value if item.metric else None,
                item.failed_checks,
                round(item.confidence or 0.0, 6),
                item.evidence_ids,
            )
            for item in report.abstentions
        ],
    }


def test_end_to_end_run_persists_valid_report_and_traces(tmp_path: Path) -> None:
    csv_path = tmp_path / "increasing_activity.csv"
    report_path = tmp_path / "report.json"
    traces_path = tmp_path / "traces.jsonl"
    _write_increasing_activity_csv(csv_path)

    result = run_pipeline(csv_path, output=report_path, traces=traces_path, seed=42)

    parsed_report = json.loads(report_path.read_text(encoding="utf-8"))
    trace_lines = traces_path.read_text(encoding="utf-8").splitlines()
    parsed_traces = [json.loads(line) for line in trace_lines]

    assert result.report_path == str(report_path)
    assert result.traces_path == str(traces_path)
    assert parsed_report["run_id"] == result.run_id
    assert parsed_report["performance"]["rows_processed"] == 8
    assert parsed_report["decision_registry"]["records"]
    assert parsed_report["insights"]
    assert parsed_report["evidence"]
    assert trace_lines
    assert {trace["pipeline_stage"] for trace in parsed_traces} >= {
        "loader",
        "feature_engineering",
        "pattern_detection",
        "evidence_validation",
        "confidence_scoring",
        "decision_generation",
    }


def test_end_to_end_lineage_references_emitted_traces(tmp_path: Path) -> None:
    csv_path = tmp_path / "increasing_activity.csv"
    report_path = tmp_path / "report.json"
    traces_path = tmp_path / "traces.jsonl"
    _write_increasing_activity_csv(csv_path)

    run_pipeline(csv_path, output=report_path, traces=traces_path, seed=42)
    report = PipelineReport.model_validate_json(report_path.read_text(encoding="utf-8"))

    trace_ids = {trace.trace_id for trace in report.traces}
    decision_trace_ids = {
        decision.trace_id
        for collection in (report.insights, report.anomalies, report.abstentions)
        for decision in collection
    }
    registry_trace_ids = {
        record.trace_id for record in report.decision_registry.records.values()
    }
    evidence_trace_ids = {evidence.trace_id for evidence in report.evidence}

    assert decision_trace_ids <= trace_ids
    assert registry_trace_ids <= trace_ids
    assert evidence_trace_ids <= trace_ids
    assert registry_trace_ids == decision_trace_ids
    assert None not in evidence_trace_ids


def test_pipeline_programmatic_run_generates_report() -> None:
    report = BehavioralInsightPipeline(seed=42).run(
        Path("benchmarks") / "increasing_activity.csv"
    )

    assert isinstance(report, PipelineReport)
    assert report.seed == 42
    assert report.performance.rows_processed > 0
    assert report.traces


def test_deterministic_runs_produce_equivalent_decisions(tmp_path: Path) -> None:
    csv_path = tmp_path / "increasing_activity.csv"
    _write_increasing_activity_csv(csv_path)

    first = BehavioralInsightPipeline(seed=42).run(csv_path)
    second = BehavioralInsightPipeline(seed=42).run(csv_path)

    assert _decision_signature(first) == _decision_signature(second)


def test_evaluate_command_persists_valid_benchmark_report(tmp_path: Path) -> None:
    benchmark_dir = tmp_path / "benchmarks"
    benchmark_dir.mkdir()
    _write_increasing_activity_csv(benchmark_dir / "increasing_activity.csv")
    (benchmark_dir / "manifest.json").write_text(
        json.dumps(
            {
                "version": "0.1.0",
                "fixtures": [
                    {
                        "file": "increasing_activity.csv",
                        "purpose": "pattern_quality",
                        "expected": "activity increase",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    output_path = tmp_path / "benchmark_report.json"

    result = evaluate_benchmarks(benchmark_dir, output=output_path, seed=42)

    parsed = json.loads(output_path.read_text(encoding="utf-8"))

    assert result.report_path == str(output_path)
    assert "traces_path" not in result.model_dump()
    assert parsed["benchmark_results"][0]["benchmark_name"] == "increasing_activity"
    assert parsed["pattern_quality"]["expected_patterns"] == 1.0
    assert parsed["trace_coverage"]["emitted_traces"] > 0.0


def test_cli_run_invocation_writes_json_artifacts(tmp_path: Path) -> None:
    csv_path = tmp_path / "increasing_activity.csv"
    report_path = tmp_path / "cli_report.json"
    traces_path = tmp_path / "cli_traces.jsonl"
    _write_increasing_activity_csv(csv_path)

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.main",
            "run",
            str(csv_path),
            "--output",
            str(report_path),
            "--traces",
            str(traces_path),
            "--seed",
            "42",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    cli_result = json.loads(completed.stdout)

    assert cli_result["report_path"] == str(report_path)
    assert json.loads(report_path.read_text(encoding="utf-8"))["run_id"] == cli_result["run_id"]
    assert all(json.loads(line) for line in traces_path.read_text(encoding="utf-8").splitlines())


def test_cli_evaluate_invocation_writes_json_report(tmp_path: Path) -> None:
    benchmark_dir = tmp_path / "benchmarks"
    benchmark_dir.mkdir()
    _write_increasing_activity_csv(benchmark_dir / "increasing_activity.csv")
    (benchmark_dir / "manifest.json").write_text(
        json.dumps(
            {
                "version": "0.1.0",
                "fixtures": [
                    {
                        "file": "increasing_activity.csv",
                        "purpose": "pattern_quality",
                        "expected": "activity increase",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    output_path = tmp_path / "cli_benchmark_report.json"

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.main",
            "evaluate",
            str(benchmark_dir),
            "--output",
            str(output_path),
            "--seed",
            "42",
        ],
        check=True,
        capture_output=True,
        text=True,
    )

    cli_result = json.loads(completed.stdout)
    benchmark_report = json.loads(output_path.read_text(encoding="utf-8"))

    assert cli_result["report_path"] == str(output_path)
    assert "traces_path" not in cli_result
    assert benchmark_report["benchmark_results"]
    assert benchmark_report["run_metadata"]["evaluation_id"] == cli_result["run_id"]


def test_cli_run_missing_csv_exits_cleanly(tmp_path: Path) -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.main",
            "run",
            str(tmp_path / "missing.csv"),
            "--output",
            str(tmp_path / "report.json"),
        ],
        capture_output=True,
        text=True,
    )

    assert completed.returncode != 0
    assert "Error:" in completed.stderr
    assert "Traceback" not in completed.stderr


def test_cli_run_invalid_csv_exits_cleanly(tmp_path: Path) -> None:
    csv_path = tmp_path / "invalid.csv"
    csv_path.write_text("user_id,date\nU1,not-a-date\n", encoding="utf-8")

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.main",
            "run",
            str(csv_path),
            "--output",
            str(tmp_path / "report.json"),
        ],
        capture_output=True,
        text=True,
    )

    assert completed.returncode != 0
    assert "Error:" in completed.stderr
    assert "Traceback" not in completed.stderr


def test_cli_evaluate_missing_benchmark_dir_exits_cleanly(tmp_path: Path) -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.main",
            "evaluate",
            str(tmp_path / "missing_benchmarks"),
            "--output",
            str(tmp_path / "benchmark_report.json"),
        ],
        capture_output=True,
        text=True,
    )

    assert completed.returncode != 0
    assert "Error:" in completed.stderr
    assert "Traceback" not in completed.stderr


def test_cli_run_unwritable_output_path_exits_cleanly(tmp_path: Path) -> None:
    csv_path = tmp_path / "increasing_activity.csv"
    _write_increasing_activity_csv(csv_path)

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "src.main",
            "run",
            str(csv_path),
            "--output",
            str(tmp_path),
        ],
        capture_output=True,
        text=True,
    )

    assert completed.returncode != 0
    assert "Error:" in completed.stderr
    assert "Traceback" not in completed.stderr
