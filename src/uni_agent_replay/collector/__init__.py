"""System-metrics collection and aggregation for record/replay runs.

The package keeps two concerns apart:

* :mod:`procfs` — pure ``/proc`` content parsers (fixture-testable).
* :mod:`sampler` — the async background sampler writing ``system.jsonl``.
* :mod:`aggregate` — per-metric statistics plus trajectory aggregation,
  written as one ``summary.json`` per record/replay batch.
"""

from .aggregate import (
    build_summary,
    metric_stats,
    percentile,
    summarize_samples,
    summarize_trajectory,
    write_summary,
)
from .sampler import SystemSampler

__all__ = [
    "SystemSampler",
    "build_summary",
    "metric_stats",
    "percentile",
    "summarize_samples",
    "summarize_trajectory",
    "write_summary",
]
