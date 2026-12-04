"""OpenTelemetry & Langfuse-compatible JSONL trace exporter for GovernedMCPServer."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Iterable

from .mcp_server import TraceSpan


def export_traces_jsonl(spans: Iterable[TraceSpan], output_path: Path) -> int:
    """Export TraceSpan records as OpenTelemetry/Langfuse-style JSONL events."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with open(output_path, "w", encoding="utf-8") as f:
        for span in spans:
            payload = {
                "schema": "langfuse-otel-v1",
                **asdict(span),
            }
            f.write(json.dumps(payload, sort_keys=True) + "\n")
            count += 1
    return count
