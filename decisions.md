# Engineering Decisions

This document records the major architectural and implementation decisions for the Behavioral Insight Engine. The project is designed as a deterministic, evidence-first analysis system where every generated claim must be supported, validated, scored, and traceable.

## Evidence-First Architecture

The central design rule is:

```text
Evidence -> Validation -> Confidence -> Decision -> Report
```

The system must not begin with a desired insight and then search for supporting data. Instead, it derives candidate patterns and anomaly candidates from the input observations, materializes evidence, validates that evidence, assigns confidence metadata, and only then generates final decisions.

This choice was made because behavioral data is often noisy and easy to overinterpret. An evidence-first architecture reduces unsupported conclusions and makes the system easier to audit.

## Deterministic Design Philosophy

The engine is deterministic by default. Pipeline execution supports a seed, defaulting to `42`, and components with stochastic internals, such as Isolation Forest, receive that seed.

Determinism was chosen to support:

- Reproducible reports
- Reliable tests
- Stable benchmark comparisons
- Easier debugging
- Auditability for downstream consumers

The system favors explicit thresholds and typed models over hidden heuristics.

## Confidence as Metadata, Not a Decision

Confidence scores are modeled as metadata attached to decisions. They are not separate decisions.

Insights, anomalies, and abstentions are decisions because they determine what the system claims, flags, or refuses to conclude. A confidence score does not make a new claim. It explains how reliable an existing decision is.

For traceability, confidence scores receive their own confidence IDs and reference the owning decision ID. They are linked through the decision registry, but they do not create independent registry decisions.

This prevents inflated decision counts and keeps the decision model semantically clean.

## Abstention Over Unsupported Conclusions

Abstention is a first-class system outcome. If the evidence is weak, incomplete, inconsistent, or below threshold, the system abstains instead of generating an unsupported insight.

Abstentions include:

- Decision ID
- User ID
- Metric
- Failed validation checks
- Reason
- Trace ID

This approach accepts fewer total insights in exchange for stronger reliability. The system is intentionally conservative because false confidence in behavioral interpretation can be more harmful than no conclusion.

## Ensemble Anomaly Detection Rationale

Anomaly detection uses an ensemble approach combining:

- Z-score detection
- Isolation Forest
- Change-point detection

These methods capture different kinds of unusual behavior:

- Z-score detection identifies point deviations from a metric baseline.
- Isolation Forest identifies values that are isolated from the observed distribution.
- Change-point detection identifies level shifts in behavior over time.

Detector agreement is used as part of anomaly validation and confidence scoring. This reduces dependence on a single detector's failure mode and gives the report a clearer explanation for why an event was flagged.

The accepted tradeoff is additional implementation complexity and dependency surface in exchange for stronger anomaly coverage and better explainability.

## Decision Registry Rationale

Every final insight, anomaly, and abstention is registered in the `DecisionRegistry`.

The registry links:

- Decision ID
- Decision type
- Evidence IDs
- Validation result
- Confidence ID
- Trace ID

This registry exists so every output can be audited after the fact. A consumer should be able to inspect a report and determine what was claimed, what evidence supported it, why validation passed or failed, what confidence score was assigned, and where the decision occurred in the execution trace.

The registry also protects against orphaned references. Tests validate that decisions, evidence, confidence scores, and traces remain internally consistent.

## Traceability and Auditability Rationale

The system persists execution traces in JSONL format. Each trace record captures stage-level or decision-level execution metadata, including latency, status, input counts, output counts, evidence IDs, decision IDs, and errors when applicable.

JSONL was chosen because it is:

- Easy to append
- Easy to stream
- Easy to inspect manually
- Friendly to log ingestion systems
- Simple to validate in tests

Traceability is not treated as an observability add-on. It is part of the product contract: behavioral conclusions should be explainable from input data through final report.

## LLM Boundary and Restrictions

The current system is deterministic and does not rely on an LLM to discover findings.

The permitted LLM boundary is intentionally narrow:

- LLMs may rewrite wording for already validated insights.
- LLMs may not create findings.
- LLMs may not alter evidence.
- LLMs may not change confidence scores.
- LLMs may not override abstention decisions.
- LLMs may not bypass validation or registry linkage.

This boundary preserves the evidence-first architecture while allowing future presentation improvements.

## Testing Strategy

The project uses unit and integration tests across the full pipeline. The current suite has 103 passing tests.

The strategy covers:

- Schema and data validation
- Feature calculations
- Pattern detection thresholds
- Anomaly detector behavior
- Evidence validation
- Confidence score bounds and monotonicity
- Abstention generation
- Decision registry integrity
- Trace persistence
- Benchmark evaluation
- CLI success and failure paths
- End-to-end deterministic runs

Tests are designed to enforce both functional behavior and architectural contracts. For example, lineage tests verify that reports reject missing decision evidence, missing confidence references, and orphaned trace links.

## Tradeoffs Accepted

### Conservative Output Volume

The engine may produce fewer insights than a more aggressive analytics system. This is intentional. The system prioritizes supported conclusions over maximizing output volume.

### Rule-Based Determinism Over Adaptive Modeling

The project uses explicit deterministic logic and configured thresholds rather than adaptive or generative reasoning. This improves reproducibility and auditability, but it may require threshold tuning for new domains.

### JSON and JSONL Artifacts Over a Database

Reports and traces are written as files rather than persisted to a database. This keeps the project portable and easy to run from the CLI. A production deployment may later add database-backed persistence.

### Ensemble Complexity

Using multiple anomaly detectors increases implementation and dependency complexity. The tradeoff is better anomaly coverage and a more defensible detector-agreement signal.

### Pydantic Models for Domain Boundaries

The project uses typed Pydantic models throughout the domain and report layer. This adds validation overhead but makes output contracts explicit and testable.

## Future Evolution Path

Recommended future improvements include:

- Add CI workflows for tests, linting, and package validation
- Add coverage reporting and enforce a minimum threshold
- Version the output schemas for `report.json` and `benchmark_report.json`
- Expand benchmark fixtures with more multi-user and edge-case scenarios
- Add richer report visualizations for trends, anomalies, confidence, and abstentions
- Add optional database persistence for traces and decision registry records
- Add domain-specific threshold profiles
- Add a guarded LLM wording layer that cannot modify evidence, validation, confidence, or decisions
- Add stronger documentation for report consumers and downstream integrations

The core architectural principle should remain stable: every behavioral claim must be evidence-backed, validated, confidence-scored, and traceable.
