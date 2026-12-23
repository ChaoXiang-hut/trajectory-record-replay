"""System-metrics collection and aggregation for record/replay runs.

The package keeps the concerns apart:

* :mod:`procfs` — pure ``/proc`` content parsers (fixture-testable).
* :mod:`cgroup` — AgentEnv resource probes: parent cgroup, firecracker slots,
  firecracker processes, sandbox inventory + guest metrics (oversubscription).
* :mod:`sampler` — the async background sampler writing ``system.jsonl`` and,
  when a resource probe is enabled, ``resources.jsonl`` / ``per_sandbox.jsonl``
  / ``cgroup_slots.jsonl``.
* :mod:`trajectory` — trajectory-derived timing metrics (model latency, TTFT,
  inter-turn gap, tool/step durations, replay serving timeline).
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
from .cgroup import (
    AenvApi,
    ResourceProbe,
    default_api_key,
    default_api_url,
    parse_cgroup_stat,
    parse_cpu_max,
    parse_kv_int,
    parse_limit,
    read_cgroup_dir,
    read_firecracker_procs,
    read_slot_cgroups,
    summarize_fc_procs,
    summarize_sandboxes,
)
from .lifecycle import ServerLogLifecycleTailer, classify_server_log_line
from .sampler import SystemSampler
from .trajectory import (
    aggregate_runs,
    build_comparison,
    comparison_markdown,
    comparison_row,
    decode_response_tool_calls,
    decode_response_usage,
    parse_session_jsonl,
    summarize_dsh_sessions_dir,
    summarize_exchange_records,
    summarize_recording,
    summarize_replay_timeline,
    summarize_resources,
    summarize_run_dir,
)

__all__ = [
    "AenvApi",
    "ResourceProbe",
    "ServerLogLifecycleTailer",
    "SystemSampler",
    "classify_server_log_line",
    "aggregate_runs",
    "build_comparison",
    "build_summary",
    "comparison_markdown",
    "comparison_row",
    "decode_response_tool_calls",
    "decode_response_usage",
    "default_api_key",
    "default_api_url",
    "metric_stats",
    "parse_cgroup_stat",
    "parse_cpu_max",
    "parse_kv_int",
    "parse_limit",
    "parse_session_jsonl",
    "percentile",
    "read_cgroup_dir",
    "read_firecracker_procs",
    "read_slot_cgroups",
    "summarize_dsh_sessions_dir",
    "summarize_exchange_records",
    "summarize_fc_procs",
    "summarize_recording",
    "summarize_replay_timeline",
    "summarize_resources",
    "summarize_run_dir",
    "summarize_samples",
    "summarize_sandboxes",
    "summarize_trajectory",
    "write_summary",
]
