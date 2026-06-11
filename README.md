# Behavioral Insight Engine

A deterministic, evidence-first Behavioral Insight Engine for analyzing daily behavioral observations and producing explainable, confidence-scored insights.

The project is implemented in Python 3.11+ and includes a complete CLI, benchmark evaluation framework, evidence validation, confidence scoring, abstention handling, decision registry, trace persistence, and user-specific report generation utilities.

Current status: **complete implementation with 103 tests passing**.

## Quick Start

```bash
pip install -r requirements.txt

python -m src.main run Chronis_TaskA_Synthetic_Behavioral_Data_v2-2.csv

python -m src.main evaluate benchmarks
```

## Project Overview

The Behavioral Insight Engine ingests daily user behavior data from CSV files, discovers meaningful behavioral patterns, detects anomalous events, validates evidence, scores confidence, and generates structured reports. Its design favors reproducible deterministic analysis over opaque generative reasoning.

The engine is intended for audit-friendly behavioral analytics workflows where unsupported claims are unacceptable. Every generated insight, anomaly, or abstention is traceable back to evidence, validation checks, confidence metadata, and execution traces.

## Problem Statement

Behavioral data often contains noisy signals, weak correlations, missing context, and isolated unusual events. A system that turns such data into recommendations or conclusions must avoid overclaiming.

This project addresses that problem by enforcing an evidence-first pipeline:

```text
Evidence -> Validation -> Confidence -> Decision -> Report
```

The engine does not generate conclusions first and search for support afterward. Candidates must pass validation before becoming insights or anomalies. When the evidence is weak, the system abstains.

## Key Features

- CSV ingestion with schema validation, date parsing, sorting, and data quality checks
- Feature engineering for rolling averages, trend slopes, percentage changes, variance, and consistency metrics
- Pattern discovery for activity, sleep, screen time, deep work, exercise, and routine consistency signals
- Ensemble anomaly detection using z-score, Isolation Forest, and change-point detection
- Evidence validation using sample size, effect size, and consistency checks
- Confidence scoring with bounded scores and explanatory confidence bands
- Abstention mechanism for weak or unsupported conclusions
- Decision registry linking decisions to evidence, validation, confidence, and traces
- JSON report generation through `report.json`
- JSONL trace persistence through `traces.jsonl`
- Benchmark evaluation through `benchmark_report.json`
- User-specific JSON and Markdown report generation
- Deterministic execution with configurable seed support
- Automated test suite with 103 passing tests

## Architecture Diagram

```text
CSV Input
   |
   v
Data Loader
   |
   v
Feature Engineering
   |
   v
+---------------------+
| Candidate Discovery |
+---------------------+
   |             |
   v             v
Pattern       Anomaly
Detection     Detection
   |             |
   +------v------+
          |
          v
Evidence Materialization
          |
          v
Evidence Validation
          |
          v
Confidence Scoring
          |
          v
Decision Generation
   |        |        |
   v        v        v
Insights  Anomalies Abstentions
   |        |        |
   +--------v--------+
            |
            v
Decision Registry
            |
            v
Reports + Traces + Evaluation
```

## Project Structure

```text
.
|-- src/
|   |-- anomalies.py       # Ensemble anomaly detection
|   |-- confidence.py      # Confidence scoring
|   |-- config.py          # Engine configuration and thresholds
|   |-- evaluator.py       # Benchmark evaluation framework
|   |-- evidence.py        # Evidence validation and abstention support
|   |-- features.py        # Feature engineering
|   |-- harness.py         # End-to-end orchestration and persistence
|   |-- insights.py        # Decision generation and registry integration
|   |-- interfaces.py      # Protocol definitions
|   |-- llm_adapter.py     # Restricted wording adapter boundary
|   |-- loader.py          # CSV loading and validation
|   |-- main.py            # CLI entry point
|   |-- models.py          # Pydantic domain and report models
|   |-- patterns.py        # Pattern detection
|   |-- pipeline.py        # Programmatic pipeline entry point
|   |-- tracing.py         # JSONL trace sink
|   |-- version.py         # Version metadata
|   `-- __init__.py
|-- tests/                 # Unit and integration tests
|-- benchmarks/            # Deterministic benchmark fixtures
|-- requirements.txt       # Runtime and test dependencies
|-- pyproject.toml         # Project metadata and pytest configuration
|-- README.md              # Project documentation
|-- decisions.md           # Engineering decision record
`-- .gitignore             # Repository hygiene rules
```

## Installation Instructions

Create and activate a virtual environment:

```bash
python -m venv .venv
```

On Windows PowerShell:

```bash
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux:

```bash
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

The project requires Python 3.11 or newer.

## Input Data

The pipeline expects a CSV with the following columns:

```text
user_id,date,steps,sleep_hours,screen_time_hours,deep_work_hours,exercise_minutes
```

Dates must be parseable as dates. Numeric metrics must be valid non-negative numbers.

## Running the Pipeline

Run the CLI against an input CSV:

```bash
python -m src.main run Chronis_TaskA_Synthetic_Behavioral_Data_v2-2.csv --output report.json --traces traces.jsonl --seed 42
```

The command writes a structured report and execution traces.

You can also call the pipeline programmatically:

```python
from pathlib import Path

from src.pipeline import BehavioralInsightPipeline

report = BehavioralInsightPipeline(seed=42).run(
    Path("Chronis_TaskA_Synthetic_Behavioral_Data_v2-2.csv")
)
```

## Running Benchmark Evaluation

Run the benchmark suite:

```bash
python -m src.main evaluate benchmarks --output benchmark_report.json --seed 42
```

Benchmark fixtures live in `benchmarks/` and are described by `benchmarks/manifest.json`.

The evaluator measures behavior across deterministic fixtures, including stable behavior, noisy behavior, insufficient evidence, increasing activity, decreasing sleep, obvious anomalies, and change points.

## Output Artifacts

### `report.json`

The main pipeline report. It includes:

- Run metadata and deterministic seed
- Generated insights
- Finalized anomalies
- Abstentions
- Pre-decision anomaly candidates
- Evidence records
- Confidence scores
- Decision registry
- Stage results
- Performance metrics

### `traces.jsonl`

Line-delimited JSON trace records. Each line represents a stage or decision trace with fields such as:

- Run ID
- Trace ID
- Pipeline stage
- Latency
- Status
- Decision ID, when applicable
- Confidence, when applicable
- Evidence IDs, when applicable
- Error message, when applicable

### `benchmark_report.json`

Benchmark evaluation output. It summarizes:

- Benchmark run metadata
- Pattern quality
- Anomaly quality
- Abstention correctness
- Confidence distribution
- Registry completeness
- Trace coverage
- Calibration metrics

## Decision Registry

The decision registry is the audit backbone of the system. Every finalized insight, anomaly, and abstention is registered with a decision ID.

Registry entries connect:

- Decision ID
- Decision type
- Evidence IDs
- Validation result
- Confidence ID
- Trace ID

This makes it possible to answer why a decision exists, what evidence supports it, which validation checks passed or failed, what confidence score was assigned, and where the decision appeared in the execution trace.

Confidence scores are not registered as separate decisions because they do not make claims by themselves. They are metadata attached to decisions.

## Confidence Scoring

Confidence scoring produces bounded scores from `0.0` to `1.0`. Scores are based on validation components such as:

- Evidence strength
- Effect size
- Consistency
- Detector agreement for anomalies

The confidence engine supports explainability by preserving the reason a score was assigned and grouping scores into interpretable confidence bands.

Confidence does not override evidence validation. A candidate with insufficient evidence must still abstain even if one component appears strong.

## Abstention

Abstention is a first-class outcome. The system abstains when a candidate fails evidence validation or does not meet confidence requirements.

Abstentions include:

- Decision ID
- User ID
- Metric
- Failed checks
- Human-readable reason
- Trace ID

This protects the system from generating unsupported behavioral claims and makes weak-evidence cases explicit in the report.

## User-Specific Report Generation

The repository includes utilities for generating user-specific reports from pipeline output. These reports are intended to provide a focused view of one user's insights, anomalies, abstentions, confidence metadata, and supporting evidence.

Typical generated artifacts include:

- `user_report_<user_id>.json`
- `user_report_<user_id>.md`
- Optional executive Markdown summaries

These generated files are excluded from version control by `.gitignore`.

## Testing

Run the full test suite:

```bash
pytest
```

Current verified status:

```text
103 passed
```

The tests cover:

- Loader validation
- Feature engineering
- Pattern detection
- Anomaly detection
- Evidence validation
- Confidence scoring
- Insight and abstention generation
- Decision registry integrity
- Trace persistence
- Benchmark evaluation
- End-to-end CLI and pipeline execution
- Determinism across repeated runs

## Future Improvements

- Add a richer top-level HTML or notebook walkthrough for benchmark scenarios
- Expand benchmark fixtures with more multi-user and edge-case datasets
- Add coverage reporting to CI
- Add structured schema documentation for `report.json` and `benchmark_report.json`
- Add optional visualization layers for patterns, anomalies, and confidence distributions
- Add strict versioned output schemas for downstream consumers
- Add optional LLM-based wording improvements while preserving the current evidence-first boundary
- Add CI workflows for linting, tests, and package build validation

## License

No license file is currently included. Add an explicit license before distributing or publishing the project broadly.
