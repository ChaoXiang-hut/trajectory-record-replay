"""Aggregate system samples and trajectory outcomes into one summary."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from ..models import RunOutcome

logger = logging.getLogger(__name__)

SCHEMA_VERSION = 1


def percentile(values: list[float], fraction: float) -> float:
    """Nearest-rank percentile of ``values`` (0.0 for an empty list)."""
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round(fraction * (len(ordered) - 1))))
    return ordered[index]


def metric_stats(values: list[float]) -> dict[str, float]:
    """mean/min/max/p50/p95 over a numeric series."""
    if not values:
        return {"count": 0, "mean": 0.0, "min": 0.0, "max": 0.0, "p50": 0.0, "p95": 0.0}
    return {
        "count": len(values),
        "mean": round(sum(values) / len(values), 3),
        "min": round(min(values), 3),
        "max": round(max(values), 3),
        "p50": round(percentile(values, 0.50), 3),
        "p95": round(percentile(values, 0.95), 3),
    }


#: Leaf metric paths worth aggregating (top-level rate and level metrics).
_SAMPLE_METRIC_PATHS = (
    ("cpu", "total"),
    ("cpu", "user"),
    ("cpu", "system"),
    ("cpu", "iowait"),
    ("mem", "MemTotal_mib"),
    ("mem", "MemAvailable_mib"),
    ("mem", "Cached_mib"),
    ("mem", "SwapFree_mib"),
    ("loadavg", "load1"),
    ("loadavg", "load5"),
    ("loadavg", "procs_running"),
    ("net", "rx_bps"),
    ("net", "tx_bps"),
    ("disk", "read_bps"),
    ("disk", "write_bps"),
    ("self", "vmrss_mib"),
    ("self", "vmhwm_mib"),
    ("self", "threads"),
    # PSI: stall time shares expose hidden CPU / memory / IO contention that
    # utilisation alone misses (the first signal of oversubscription pain).
    ("psi", "cpu", "some_avg60"),
    ("psi", "cpu", "some_total"),
    ("psi", "memory", "some_avg60"),
    ("psi", "memory", "full_avg60"),
    ("psi", "memory", "some_total"),
    ("psi", "io", "some_avg60"),
    ("psi", "io", "full_avg60"),
    # vmstat: OOM kills and page-fault counters.
    ("vmstat", "oom_kill"),
    ("vmstat", "pgmajfault"),
    ("vmstat", "pgfault"),
)


def summarize_samples(samples: list[dict[str, Any]]) -> dict[str, Any]:
    """Per-metric statistics over the sampler's JSONL samples."""
    summary: dict[str, Any] = {
        "sample_count": len(samples),
        "metrics": {},
    }
    if samples:
        summary["first_ts"] = samples[0].get("ts")
        summary["last_ts"] = samples[-1].get("ts")
        summary["duration_s"] = round(float(samples[-1].get("ts", 0)) - float(samples[0].get("ts", 0)), 3)
    for path in _SAMPLE_METRIC_PATHS:
        # Value at path may be nested (psi.cpu.some_avg60); carry deltas where
        # the metric is a monotone counter so totals are comparable across runs.
        raw_values = []
        deltas: list[float] = []
        prev = None
        for sample in samples:
            cur: Any = sample
            for key in path:
                cur = cur.get(key) if isinstance(cur, dict) else None
                if cur is None:
                    break
            if cur is None:
                continue
            try:
                value = float(cur)
            except (TypeError, ValueError):
                continue
            raw_values.append(value)
            if prev is not None:
                deltas.append(value - prev)
            prev = value
        if raw_values:
            name = ".".join(path)
            summary["metrics"][name] = metric_stats(raw_values)
            if path[0] == "vmstat" or (len(path) == 3 and path[-1].endswith("_total")):
                summary["metrics"][name]["delta_total"] = round(sum(deltas), 3)
    return summary


def summarize_trajectory(
    mode: str,
    outcomes: list[RunOutcome],
    *,
    run_summaries: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Aggregate run outcomes (and manifest run summaries) for one batch.

    ``mode`` is ``"record"`` or ``"replay"``; the exchange counters differ
    (exchanges recorded vs. matched/missed on replay).
    """
    walls = [outcome.wall_s for outcome in outcomes]
    rewards = [float(outcome.reward) for outcome in outcomes if isinstance(outcome.reward, (int, float))]
    finished = [1.0 if outcome.finished else 0.0 for outcome in outcomes if outcome.finished is not None]
    summary: dict[str, Any] = {
        "mode": mode,
        "runs": len(outcomes),
        "succeeded": sum(1 for outcome in outcomes if outcome.error is None),
        "failed": sum(1 for outcome in outcomes if outcome.error is not None),
        "wall_s": metric_stats(walls),
        "reward_rate": round(sum(1 for r in rewards if r > 0) / len(rewards), 4) if rewards else None,
        "reward_mean": round(sum(rewards) / len(rewards), 4) if rewards else None,
        "finished_rate": round(sum(finished) / len(finished), 4) if finished else None,
    }
    if mode == "record":
        summary["exchanges_recorded"] = sum(o.exchange_count for o in outcomes)
        summary["incomplete_runs"] = sum(1 for o in outcomes if (o.boundary_stats or {}).get("incomplete"))
        summary["error_responses"] = sum((o.boundary_stats or {}).get("error_responses", 0) for o in outcomes)
        if run_summaries:
            summary["request_bytes_total"] = sum(int(r.get("request_bytes") or 0) for r in run_summaries)
            summary["response_bytes_total"] = sum(int(r.get("response_bytes") or 0) for r in run_summaries)
    else:
        summary["exchanges_matched"] = sum((o.boundary_stats or {}).get("matched", 0) for o in outcomes)
        summary["exchanges_total"] = sum((o.boundary_stats or {}).get("total", 0) for o in outcomes)
        summary["exchanges_remaining"] = sum((o.boundary_stats or {}).get("remaining", 0) for o in outcomes)
        summary["replay_misses"] = sum((o.boundary_stats or {}).get("misses", 0) for o in outcomes)
    summary["per_run"] = [
        {
            "run_id": o.run_id,
            "wall_s": round(o.wall_s, 3),
            "exchange_count": o.exchange_count,
            "error": o.error,
        }
        for o in outcomes
    ]
    return summary


def build_summary(
    mode: str,
    *,
    recording_id: str | None = None,
    system: dict[str, Any] | None = None,
    trajectory: dict[str, Any] | None = None,
) -> dict[str, Any]:
    from ..models import now_iso

    return {
        "schema_version": SCHEMA_VERSION,
        "created_at": now_iso(),
        "mode": mode,
        "recording_id": recording_id,
        "system": system,
        "trajectory": trajectory,
    }


def write_summary(path: Path, summary: dict[str, Any]) -> None:
    """Atomic JSON write of the combined metrics summary."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    tmp.replace(path)
