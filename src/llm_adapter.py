"""Future LLM adapter boundary.

LLM integrations may only improve wording for already validated insights. They
must not generate findings, modify evidence, change confidence, or override
abstention decisions.
"""

from __future__ import annotations

from typing import Protocol

from src.models import Insight


class InsightWordingAdapter(Protocol):
    """Interface for presentation-only insight wording changes."""

    def rewrite(self, insight: Insight) -> str:
        """Return improved wording while preserving the original decision."""
        ...


class NoOpInsightWordingAdapter:
    """Default wording adapter that performs no LLM calls."""

    def rewrite(self, insight: Insight) -> str:
        """Return the deterministic statement unchanged."""
        return insight.statement
