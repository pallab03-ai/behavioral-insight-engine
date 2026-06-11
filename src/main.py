"""Command-line interface for the Behavioral Insight Engine."""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import typer

from src.evaluator import BehavioralEvaluator
from src.harness import BehavioralInsightHarness
from src.models import CliEvaluateResult, CliRunResult, EvaluationRunMetadata


app = typer.Typer(help="Behavioral Insight Engine CLI.")


@app.command()
def run(
    input_path: Path,
    output: Path = typer.Option(Path("report.json"), "--output"),
    traces: Path = typer.Option(Path("traces.jsonl"), "--traces"),
    seed: int = typer.Option(42, "--seed"),
) -> None:
    """Run the pipeline and persist report/traces artifacts."""
    result = _cli_action(lambda: run_pipeline(input_path=input_path, output=output, traces=traces, seed=seed))
    typer.echo(result.model_dump_json())


@app.command()
def evaluate(
    benchmarks_path: Path,
    output: Path = typer.Option(Path("benchmark_report.json"), "--output"),
    seed: int = typer.Option(42, "--seed"),
) -> None:
    """Run benchmark fixture evaluation and persist an evaluation report."""
    result = _cli_action(lambda: evaluate_benchmarks(benchmarks_path=benchmarks_path, output=output, seed=seed))
    typer.echo(result.model_dump_json())


def run_pipeline(
    input_path: Path,
    output: Path = Path("report.json"),
    traces: Path = Path("traces.jsonl"),
    seed: int = 42,
) -> CliRunResult:
    """Programmatic implementation of the CLI run command."""
    started_at = time.perf_counter()
    report = BehavioralInsightHarness(seed=seed).run(input_path, output, traces)
    return CliRunResult(
        run_id=report.run_id,
        report_path=str(output),
        traces_path=str(traces),
        runtime_seconds=max(0.0, time.perf_counter() - started_at),
    )


def evaluate_benchmarks(
    benchmarks_path: Path,
    output: Path = Path("benchmark_report.json"),
    seed: int = 42,
) -> CliEvaluateResult:
    """Programmatic implementation of the CLI evaluate command."""
    started_at = time.perf_counter()
    benchmark_dir = Path(benchmarks_path)
    if not benchmark_dir.exists():
        raise FileNotFoundError(f"benchmark directory does not exist: {benchmark_dir}")
    if not benchmark_dir.is_dir():
        raise NotADirectoryError(f"benchmark path is not a directory: {benchmark_dir}")

    evaluator = BehavioralEvaluator(benchmark_dir)
    specs = evaluator.load_manifest()

    reports = {}
    for spec in specs:
        fixture_path = benchmark_dir / spec.file
        report = BehavioralInsightHarness(seed=seed).execute(
            fixture_path,
            benchmark_name=spec.benchmark_name,
        )
        reports[spec.benchmark_name] = report

    completed_at = datetime.now(timezone.utc)
    runtime_seconds = max(0.0, time.perf_counter() - started_at)
    run_metadata = EvaluationRunMetadata(
        evaluation_id=f"eval_{int(started_at * 1_000_000)}",
        benchmark_name=str(benchmark_dir),
        started_at=datetime.fromtimestamp(completed_at.timestamp() - runtime_seconds, timezone.utc),
        completed_at=completed_at,
        runtime_seconds=runtime_seconds,
    )
    evaluation = evaluator.evaluate_benchmarks(reports, run_metadata=run_metadata)

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(evaluation.model_dump(mode="json"), sort_keys=True, indent=2),
        encoding="utf-8",
    )

    return CliEvaluateResult(
        run_id=run_metadata.evaluation_id,
        report_path=str(output),
        runtime_seconds=runtime_seconds,
    )


def _cli_action(action):
    """Run a CLI action and render expected failures without a traceback."""
    try:
        return action()
    except Exception as exc:
        typer.echo(f"Error: {exc}", err=True)
        raise typer.Exit(code=1) from exc


if __name__ == "__main__":
    app()
