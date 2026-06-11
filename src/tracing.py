"""Trace persistence for pipeline observability."""

from __future__ import annotations

import json
from pathlib import Path
from collections.abc import Iterable

from src.models import TraceRecord


class TraceSink:
    """Persist or collect trace records emitted by pipeline stages."""

    def __init__(self, path: Path) -> None:
        """Create a JSONL trace sink for one run."""
        self.path = Path(path)

    def write(self, record: TraceRecord) -> None:
        """Append one trace record as a deterministic JSON object line."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(self._serialize(record))
            handle.write("\n")

    def write_all(self, records: Iterable[TraceRecord]) -> None:
        """Write trace records as JSONL, replacing any existing file."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(self._serialize(record))
                handle.write("\n")

    def _serialize(self, record: TraceRecord) -> str:
        """Serialize a trace with stable key ordering and JSON-compatible values."""
        return json.dumps(
            record.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
        )
