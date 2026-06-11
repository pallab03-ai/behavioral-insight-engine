"""Benchmark and report evaluation for completed pipeline reports."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, pstdev

from src.models import (
    BenchmarkEvaluationResult,
    ConfidenceBand,
    EvaluationReport,
    EvaluationRunMetadata,
    PatternCalibrationMetrics,
    PipelineReport,
    ThresholdStatistics,
)


class EvaluationError(ValueError):
    """Raised when benchmark metadata or reports cannot be evaluated."""


@dataclass(frozen=True)
class BenchmarkSpec:
    """Parsed benchmark fixture expectation from the manifest."""

    file: str
    purpose: str
    expected: str

    @property
    def benchmark_name(self) -> str:
        """Return the fixture name without a CSV suffix."""
        return Path(self.file).stem

    @property
    def expected_patterns(self) -> int:
        """Return expected positive pattern decisions for this benchmark."""
        if self.purpose == "pattern_quality":
            return 1
        return 0

    @property
    def expected_anomalies(self) -> int:
        """Return expected positive anomaly decisions for this benchmark."""
        if self.purpose in {"anomaly_quality", "change_point_detection"}:
            return 1
        return 0

    @property
    def expected_abstentions(self) -> int:
        """Return expected abstention decisions for this benchmark."""
        expected = self.expected.lower()
        if self.purpose == "abstention_quality":
            return 1
        if "abstention" in expected or "insufficient evidence" in expected:
            return 1
        return 0


class BehavioralEvaluator:
    """Evaluate pipeline outputs for benchmark expectations and reporting quality."""

    def __init__(self, benchmarks_path: Path | str = Path("benchmarks")) -> None:
        """Create an evaluator bound to a benchmark fixture directory."""
        self.benchmarks_path = Path(benchmarks_path)

    def load_manifest(self, manifest_path: Path | None = None) -> list[BenchmarkSpec]:
        """Parse benchmark fixture expectations from a manifest file."""
        path = manifest_path or self.benchmarks_path / "manifest.json"
        if not path.exists():
            raise EvaluationError(f"benchmark manifest does not exist: {path}")

        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise EvaluationError(f"benchmark manifest is not valid JSON: {path}") from exc

        fixtures = payload.get("fixtures")
        if not isinstance(fixtures, list):
            raise EvaluationError("benchmark manifest must include a fixtures list")

        specs: list[BenchmarkSpec] = []
        for item in fixtures:
            if not isinstance(item, dict):
                raise EvaluationError("benchmark fixture entries must be objects")
            try:
                specs.append(
                    BenchmarkSpec(
                        file=str(item["file"]),
                        purpose=str(item["purpose"]),
                        expected=str(item["expected"]),
                    )
                )
            except KeyError as exc:
                raise EvaluationError(f"benchmark fixture missing required key: {exc}") from exc
        return specs

    def evaluate(
        self,
        report: PipelineReport,
        run_metadata: EvaluationRunMetadata | None = None,
    ) -> EvaluationReport:
        """Evaluate one completed pipeline report against its benchmark metadata."""
        spec = self._spec_for_report(report)
        return self._build_report(
            reports_by_benchmark={spec.benchmark_name: report},
            specs=[spec],
            run_metadata=run_metadata or self._report_run_metadata(report),
        )

    def evaluate_benchmarks(
        self,
        reports_by_benchmark: dict[str, PipelineReport],
        run_metadata: EvaluationRunMetadata | None = None,
    ) -> EvaluationReport:
        """Evaluate multiple completed reports against all manifest benchmarks."""
        specs = self.load_manifest()
        return self._build_report(
            reports_by_benchmark=reports_by_benchmark,
            specs=specs,
            run_metadata=run_metadata,
        )

    def _build_report(
        self,
        *,
        reports_by_benchmark: dict[str, PipelineReport],
        specs: list[BenchmarkSpec],
        run_metadata: EvaluationRunMetadata | None,
    ) -> EvaluationReport:
        """Create an aggregate evaluation report from report outputs and specs."""
        benchmark_results: list[BenchmarkEvaluationResult] = []
        included_reports: list[PipelineReport] = []

        for spec in specs:
            report = reports_by_benchmark.get(spec.benchmark_name)
            result = self._evaluate_benchmark(spec, report)
            benchmark_results.append(result)
            if report is not None:
                included_reports.append(report)

        return EvaluationReport(
            run_metadata=run_metadata,
            benchmark_results=benchmark_results,
            pattern_quality=self._pattern_quality(benchmark_results),
            pattern_calibration=self._pattern_calibration(included_reports, benchmark_results),
            anomaly_quality=self._anomaly_quality(benchmark_results),
            confidence_calibration=self._confidence_calibration(included_reports),
            abstention_quality=self._abstention_quality(benchmark_results),
            trace_coverage=self._trace_coverage(included_reports),
            decision_registry_completeness=self._registry_completeness(included_reports),
        )

    def _evaluate_benchmark(
        self, spec: BenchmarkSpec, report: PipelineReport | None
    ) -> BenchmarkEvaluationResult:
        """Evaluate one benchmark expectation against one optional report."""
        detected_patterns = len(report.insights) if report is not None else 0
        detected_anomalies = len(report.anomalies) if report is not None else 0
        generated_abstentions = len(report.abstentions) if report is not None else 0
        return BenchmarkEvaluationResult(
            benchmark_name=spec.benchmark_name,
            file=spec.file,
            purpose=spec.purpose,
            expected=spec.expected,
            expected_patterns=spec.expected_patterns,
            detected_patterns=detected_patterns,
            expected_anomalies=spec.expected_anomalies,
            detected_anomalies=detected_anomalies,
            expected_abstentions=spec.expected_abstentions,
            generated_abstentions=generated_abstentions,
            pattern_match=self._matches_expectation(detected_patterns, spec.expected_patterns),
            anomaly_match=self._matches_expectation(detected_anomalies, spec.expected_anomalies),
            abstention_match=self._matches_expectation(
                generated_abstentions, spec.expected_abstentions
            ),
        )

    def _spec_for_report(self, report: PipelineReport) -> BenchmarkSpec:
        """Resolve the manifest fixture for a single report."""
        benchmark_name = str(report.metadata.get("benchmark_name", ""))
        if not benchmark_name:
            existing_metadata = report.evaluation.run_metadata if report.evaluation else None
            benchmark_name = existing_metadata.benchmark_name if existing_metadata else ""
        if not benchmark_name:
            raise EvaluationError("report metadata must include benchmark_name for evaluation")

        for spec in self.load_manifest():
            if benchmark_name in {spec.benchmark_name, spec.file}:
                return spec
        raise EvaluationError(f"benchmark not found in manifest: {benchmark_name}")

    def _report_run_metadata(self, report: PipelineReport) -> EvaluationRunMetadata | None:
        """Return existing evaluation metadata embedded in a report, if present."""
        if report.evaluation is None:
            return None
        return report.evaluation.run_metadata

    def _pattern_quality(self, results: list[BenchmarkEvaluationResult]) -> dict[str, float]:
        """Calculate aggregate pattern recall metrics."""
        detected = sum(item.detected_patterns for item in results)
        expected = sum(item.expected_patterns for item in results)
        return {
            "detected_patterns": float(detected),
            "expected_patterns": float(expected),
            "pattern_recall": self._recall(detected, expected),
        }

    def _anomaly_quality(self, results: list[BenchmarkEvaluationResult]) -> dict[str, float]:
        """Calculate aggregate anomaly recall metrics."""
        detected = sum(item.detected_anomalies for item in results)
        expected = sum(item.expected_anomalies for item in results)
        return {
            "detected_anomalies": float(detected),
            "expected_anomalies": float(expected),
            "anomaly_recall": self._recall(detected, expected),
        }

    def _confidence_calibration(self, reports: list[PipelineReport]) -> dict[str, float]:
        """Calculate confidence distribution, band distribution, and consistency."""
        scores = [score.score for report in reports for score in report.confidence_scores]
        bands = [score.confidence_band for report in reports for score in report.confidence_scores]
        metrics: dict[str, float] = {
            "confidence_count": float(len(scores)),
            "confidence_mean": float(mean(scores)) if scores else 0.0,
            "confidence_min": float(min(scores)) if scores else 0.0,
            "confidence_max": float(max(scores)) if scores else 0.0,
            "confidence_consistency": self._confidence_consistency(scores),
        }
        for band in ConfidenceBand:
            metrics[f"confidence_band_{band.value.lower()}"] = float(bands.count(band))
        return metrics

    def _abstention_quality(self, results: list[BenchmarkEvaluationResult]) -> dict[str, float]:
        """Calculate aggregate abstention expectation metrics."""
        generated = sum(item.generated_abstentions for item in results)
        expected = sum(item.expected_abstentions for item in results)
        return {
            "generated_abstentions": float(generated),
            "expected_abstentions": float(expected),
            "abstention_accuracy": self._recall(generated, expected),
        }

    def _trace_coverage(self, reports: list[PipelineReport]) -> dict[str, float]:
        """Calculate emitted trace coverage against report stage expectations."""
        emitted = sum(len(report.traces) for report in reports)
        expected = sum(len(report.stage_results) for report in reports)
        if expected == 0:
            expected = emitted
        return {
            "emitted_traces": float(emitted),
            "expected_traces": float(expected),
            "trace_coverage": self._recall(emitted, expected),
        }

    def _registry_completeness(self, reports: list[PipelineReport]) -> dict[str, float]:
        """Calculate registry completeness against generated decision outputs."""
        registry_entries = sum(len(report.decision_registry.records) for report in reports)
        expected_entries = sum(
            len(report.insights) + len(report.anomalies) + len(report.abstentions)
            for report in reports
        )
        return {
            "registry_entries": float(registry_entries),
            "expected_registry_entries": float(expected_entries),
            "registry_completeness": self._recall(registry_entries, expected_entries),
        }

    def _pattern_calibration(
        self,
        reports: list[PipelineReport],
        results: list[BenchmarkEvaluationResult],
    ) -> PatternCalibrationMetrics:
        """Return existing pattern calibration or derive basic benchmark rejection counts."""
        for report in reports:
            if report.evaluation and report.evaluation.pattern_calibration:
                return report.evaluation.pattern_calibration

        considered = sum(item.expected_patterns + item.detected_patterns for item in results)
        rejected = sum(
            1
            for item in results
            if item.expected_patterns > 0 and item.detected_patterns < item.expected_patterns
        )
        accepted = max(0, considered - rejected)
        rejection_reason_counts = {"missed_expected_pattern": rejected} if rejected else {}
        return PatternCalibrationMetrics(
            candidate_patterns_considered=considered,
            candidate_patterns_rejected=rejected,
            rejection_reason_counts=rejection_reason_counts,
            threshold_statistics={
                "benchmark_expectation": ThresholdStatistics(
                    candidates_considered=considered,
                    candidates_rejected=rejected,
                    candidates_accepted=accepted,
                )
            },
        )

    def _matches_expectation(self, actual: int, expected: int) -> bool:
        """Return whether an observed count satisfies an expected count."""
        if expected == 0:
            return actual == 0
        return actual >= expected

    def _recall(self, detected: int, expected: int) -> float:
        """Calculate bounded recall-like coverage for count metrics."""
        if expected == 0:
            return 1.0 if detected == 0 else 0.0
        return float(max(0.0, min(1.0, detected / expected)))

    def _confidence_consistency(self, scores: list[float]) -> float:
        """Score confidence consistency as inverse population spread."""
        if len(scores) <= 1:
            return 1.0 if scores else 0.0
        return float(max(0.0, min(1.0, 1.0 - pstdev(scores))))
