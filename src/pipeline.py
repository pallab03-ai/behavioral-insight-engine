"""Pipeline entry point for programmatic Behavioral Insight Engine runs."""

from __future__ import annotations

from pathlib import Path

from src.harness import BehavioralInsightHarness
from src.models import PipelineReport


class BehavioralInsightPipeline:
    """Domain pipeline for transforming observations into decisions."""

    def __init__(self, seed: int = 42) -> None:
        """Create a deterministic pipeline configuration."""
        self.seed = seed

    def run(self, input_path: Path) -> PipelineReport:
        """Run the domain pipeline and return an in-memory report."""
        return BehavioralInsightHarness(seed=self.seed).execute(input_path)
