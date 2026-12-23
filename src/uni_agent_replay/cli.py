"""Command-line interface: record, replay, and selfcheck."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import importlib
import json
import os
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from . import __version__
from .collector import (
    SystemSampler,
    build_comparison,
    build_summary,
    comparison_markdown,
    summarize_samples,
    summarize_trajectory,
    write_summary,
)
from .collector.aggregate import percentile as _percentile
from .collector.cgroup import AenvApi, ResourceProbe
from .collector.trajectory import summarize_dsh_sessions_dir, summarize_replay_timeline
from .models import Manifest, validate_run_id


def _add_gateway_common_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--recordings-dir", type=Path, default=Path("recordings"))
    p.add_argument("--log-root", type=Path, default=Path("runs/record-logs"))
    p.add_argument("--concurrency", "--max-concurrent-sessions", dest="concurrency", type=int, default=1)
    p.add_argument("--no-metrics", action="store_true")
    p.add_argument("--metrics-interval", type=float, default=1.0)
    p.add_argument("--metrics-dir", type=Path, default=None)
    p.add_argument("--resource-probe", action="store_true")
    p.add_argument("--cgroup-base", default="/sys/fs/cgroup/aenv")
    p.add_argument("--aenv-api-url", default=None)
    p.add_argument("--aenv-api-key", default=None)
    p.add_argument(
        "--sandbox-tag",
        default=None,
        help="owner tag written to AgentEnv sandbox metadata (metadata.uni_replay_tag) and used to "
        "filter collector inventory/guest metrics to this job's sandboxes (default: recording id, "
        "or <recording-id>-replay for gw-replay)",
    )
    p.add_argument(
        "--report-dir",
        type=Path,
        default=None,
        help="after the run (and collector has stopped) auto-generate data/figures/README here "
        "(default: <recordings-dir>/<recording-id>/analysis for record, "
        "<log-root>/analysis-<recording-id> for replay)",
    )
    p.add_argument(
        "--no-report",
        action="store_true",
        help="skip the automatic analysis report (data/figures/README) after the run",
    )
    p.add_argument(
        "--host-metrics-dir",
        type=Path,
        default=None,
        help="113 collector metrics directory for this tag (system/resources/per_sandbox/cgroup_slots "
        "JSONL); when present its host-side samples are merged into the report",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="uni-agent-replay",
        description="Record uni-agent model traffic and replay it without an LLM.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)

    record = sub.add_parser("record", help="run tasks against a real model and record the traffic")
    record.add_argument("--job", type=Path, default=None, help="JSON job file (see examples/smoke-job.json)")
    record.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help="JSONL dataset in the uni-agent inference shape "
        "(rows with prompt + extra_info.tools_kwargs.task), one run per row",
    )
    record.add_argument("--upstream", required=True, help="real model base URL, e.g. http://host:8000/v1")
    record.add_argument("--recordings-dir", type=Path, default=Path("recordings"))
    record.add_argument("--recording-id", default=None)
    record.add_argument("--log-root", type=Path, default=Path("runs/record-logs"))
    record.add_argument("--host", default="127.0.0.1")
    record.add_argument("--port", type=int, default=0)
    record.add_argument("--concurrency", type=int, default=1)
    record.add_argument(
        "--agent-host",
        default=None,
        help="hostname agents use to reach the boundary, e.g. host.docker.internal for in-sandbox "
        "agents (binds the boundary on 0.0.0.0, injects the docker host-gateway route)",
    )
    record.add_argument(
        "--agent-port",
        type=int,
        default=None,
        help="port as agents address the boundary (e.g. an AgentEnv proxy_port mapping); "
        "auto-detected from agentenv sandbox_kwargs.proxy_port when omitted",
    )
    record.add_argument("--upstream-timeout", type=float, default=600.0)
    record.add_argument(
        "--no-metrics",
        action="store_true",
        help="disable system metrics collection (on by default)",
    )
    record.add_argument("--metrics-interval", type=float, default=1.0, help="system metrics sampling interval (s)")
    record.add_argument(
        "--metrics-dir",
        type=Path,
        default=None,
        help="metrics output dir (default: <recording dir>/metrics)",
    )
    record.add_argument(
        "--resource-probe",
        action="store_true",
        help="also sample AgentEnv cgroup / firecracker / sandbox API metrics "
        "(run on the AgentEnv host for meaningful numbers)",
    )
    record.add_argument("--cgroup-base", default="/sys/fs/cgroup/aenv", help="AgentEnv parent cgroup path")
    record.add_argument(
        "--aenv-api-url", default=None, help="AgentEnv control-plane URL (default: env or 127.0.0.1:8000)"
    )
    record.add_argument("--aenv-api-key", default=None, help="AgentEnv API key (default: env AGENTENV_API_KEY)")
    record.add_argument("--model-name", default=None, help="model name for dataset mode (job files carry their own)")
    record.add_argument("--timeout", type=float, default=None, help="per-run timeout in dataset mode")
    record.add_argument(
        "--boundary-token",
        default=os.environ.get("UNI_REPLAY_BOUNDARY_TOKEN"),
        help="shared bearer token agents use against the boundary (env UNI_REPLAY_BOUNDARY_TOKEN); "
        "required when binding a non-loopback interface",
    )

    replay = sub.add_parser("replay", help="replay a recording with no model at all")
    replay.add_argument("--recording-id", required=True)
    replay.add_argument("--recordings-dir", type=Path, default=Path("recordings"))
    replay.add_argument("--runs", nargs="*", default=None, help="subset of recorded run ids (default: all)")
    replay.add_argument("--replicas", type=int, default=1)
    replay.add_argument("--log-root", type=Path, default=Path("runs/replay-logs"))
    replay.add_argument("--host", default="127.0.0.1")
    replay.add_argument("--port", type=int, default=0)
    replay.add_argument("--concurrency", type=int, default=1)
    replay.add_argument(
        "--agent-host",
        default=None,
        help="hostname agents use to reach the boundary, e.g. host.docker.internal for in-sandbox agents",
    )
    replay.add_argument(
        "--agent-port",
        type=int,
        default=None,
        help="port as agents address the boundary; auto-detected from agentenv proxy_port when omitted",
    )
    replay.add_argument(
        "--relocate",
        action="append",
        default=None,
        metavar="FROM:TO",
        help="rewrite a recorded path prefix in served responses (e.g. /goa:/testbed) when the "
        "replay runs in a different workdir; repeatable",
    )
    replay.add_argument("--timeout", type=float, default=1800.0)
    replay.add_argument(
        "--boundary-token",
        default=os.environ.get("UNI_REPLAY_BOUNDARY_TOKEN"),
        help="shared bearer token agents use against the boundary (env UNI_REPLAY_BOUNDARY_TOKEN)",
    )
    replay.add_argument("--no-verify", action="store_true", help="skip blob hash verification on load")
    replay.add_argument("--no-metrics", action="store_true", help="disable system metrics collection (on by default)")
    replay.add_argument("--metrics-interval", type=float, default=1.0, help="system metrics sampling interval (s)")
    replay.add_argument(
        "--metrics-dir",
        type=Path,
        default=None,
        help="metrics output dir (default: <log-root>/metrics-<recording-id>)",
    )
    replay.add_argument(
        "--resource-probe",
        action="store_true",
        help="also sample AgentEnv cgroup / firecracker / sandbox API metrics "
        "(run on the AgentEnv host for meaningful numbers)",
    )
    replay.add_argument("--cgroup-base", default="/sys/fs/cgroup/aenv", help="AgentEnv parent cgroup path")
    replay.add_argument(
        "--aenv-api-url", default=None, help="AgentEnv control-plane URL (default: env or 127.0.0.1:8000)"
    )
    replay.add_argument("--aenv-api-key", default=None, help="AgentEnv API key (default: env AGENTENV_API_KEY)")
    replay.add_argument("--out", type=Path, default=None, help="write a JSON replay report here")
    replay.add_argument(
        "--pacing",
        action="store_true",
        help="replay each exchange with its recorded model service time (scheduler research; slower by design)",
    )

    verify = sub.add_parser("verify", help="deep-check a replay report against its recording")
    verify.add_argument("--recording-id", required=True)
    verify.add_argument("--recordings-dir", type=Path, default=Path("recordings"))
    verify.add_argument("--report", type=Path, required=True, help="JSON report written by replay --out")
    verify.add_argument("--no-verify", action="store_true", help="skip blob hash verification on load")

    report = sub.add_parser("report", help="compare metrics summaries across experiment tags")
    report.add_argument("--tags", nargs="+", required=True, help="experiment tags to compare side by side")
    report.add_argument(
        "--metrics-root",
        type=Path,
        default=None,
        help="directory holding <tag>/summary.json (default: each tag may be a path to summary.json or a directory)",
    )
    report.add_argument("--out", type=Path, default=None, help="write Markdown comparison table to this file")
    report.add_argument("--format", choices=("json", "markdown"), default="markdown")

    merge = sub.add_parser(
        "merge-metrics",
        help="merge a host-side collector_summary.json (system/resources from the AgentEnv host) into a summary.json",
    )
    merge.add_argument("--summary", type=Path, required=True, help="summary.json written by record/replay")
    merge.add_argument(
        "--host-summary", type=Path, required=True, help="collector_summary.json from the 113 host daemon"
    )
    merge.add_argument("--out", type=Path, default=None, help="write merged summary here (default: in place)")
    merge.add_argument(
        "--no-out-dir", action="store_true", help="do not copy the host JSONL samples next to summary.json"
    )

    gw_record = sub.add_parser(
        "gw-record", help="record via the real uni-agent GatewayActor (gateway<->llmserver boundary)"
    )
    _add_gateway_common_args(gw_record)
    gw_record.add_argument("--job", type=Path, default=None)
    gw_record.add_argument("--recording-id", default=None)
    gw_record.add_argument("--dataset", type=Path, default=None)
    gw_record.add_argument(
        "--parquet",
        type=Path,
        default=None,
        help="real validation parquet (prompt + extra_info.tools_kwargs.task); pair with --task-config-path",
    )
    gw_record.add_argument(
        "--task-config-path",
        default=os.environ.get("TASK_CONFIG"),
        help="framework task-config YAML (e.g. task_config_deepseek_harness_agentenv.yaml); task defaults "
        "(agent/sandbox) are inherited from it instead of being repeated in the plugin (default: env TASK_CONFIG)",
    )
    gw_record.add_argument(
        "--upstream", required=True, help="vLLM OpenAI-compatible base URL, e.g. http://host:8080/v1"
    )
    gw_record.add_argument("--model-name", default=None)
    gw_record.add_argument("--timeout", type=float, default=None)
    gw_record.add_argument(
        "--tokenizer",
        default=os.environ.get("GATEWAY_TOKENIZER_PATH"),
        help="tokenizer.json path (or directory) for the served model",
    )
    gw_record.add_argument(
        "--tool-parser",
        default=os.environ.get("TOOL_PARSER", "qwen3_coder"),
        help="gateway tool parser (default: env TOOL_PARSER or qwen3_coder, matching the real framework)",
    )
    gw_record.add_argument(
        "--hf-model-type",
        default=os.environ.get("HF_MODEL_TYPE", "qwen3_5"),
        help="gateway hf_model_type (default: env HF_MODEL_TYPE or qwen3_5)",
    )
    gw_record.add_argument(
        "--bind-address", default=None, help="UNI_AGENT_GATEWAY_BIND_ADDRESS (host the gateway binds)"
    )
    gw_record.add_argument("--upstream-timeout", type=float, default=900.0)
    gw_record.add_argument(
        "--session-temperature",
        type=float,
        default=None,
        help="session default temperature; omit to let the agent's own request / framework sampling params decide",
    )
    gw_record.add_argument(
        "--session-max-tokens",
        type=int,
        default=None,
        help="session default max_tokens; omit to let the agent's own request / framework sampling params decide",
    )
    gw_record.add_argument("--reasoning-effort", default=None)
    gw_record.add_argument("--enable-thinking", action="store_true")

    gw_replay = sub.add_parser("gw-replay", help="replay through the real uni-agent GatewayActor with no model")
    _add_gateway_common_args(gw_replay)
    gw_replay.add_argument("--recording-id", required=True)
    gw_replay.add_argument("--runs", nargs="*", default=None)
    gw_replay.add_argument("--replicas", type=int, default=1)
    gw_replay.add_argument("--tokenizer", default=os.environ.get("GATEWAY_TOKENIZER_PATH"))
    gw_replay.add_argument(
        "--tool-parser",
        default=os.environ.get("TOOL_PARSER", "qwen3_coder"),
        help="gateway tool parser (default: env TOOL_PARSER or qwen3_coder)",
    )
    gw_replay.add_argument(
        "--hf-model-type",
        default=os.environ.get("HF_MODEL_TYPE", "qwen3_5"),
        help="gateway hf_model_type (default: env HF_MODEL_TYPE or qwen3_5)",
    )
    gw_replay.add_argument(
        "--task-config-path",
        default=os.environ.get("TASK_CONFIG"),
        help="framework task-config YAML (default: env TASK_CONFIG; recordings also remember the path)",
    )
    gw_replay.add_argument("--bind-address", default=None)
    gw_replay.add_argument("--session-temperature", type=float, default=None)
    gw_replay.add_argument("--session-max-tokens", type=int, default=None)
    gw_replay.add_argument("--reasoning-effort", default=None)
    gw_replay.add_argument("--enable-thinking", action="store_true")
    gw_replay.add_argument("--out", type=Path, default=None, help="write a JSON replay report here")
    gw_replay.add_argument(
        "--pacing",
        action="store_true",
        help="serve each recorded response after its recorded upstream service time (high fidelity)",
    )
    gw_replay.add_argument(
        "--pacing-max-s",
        type=float,
        default=0.0,
        help="cap on a single paced model delay; <= 0 (default) means no cap so the recorded upstream "
        "service time is reproduced verbatim",
    )
    gw_replay.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="replay recordings whose manifest is not complete (drops exchanges that never completed)",
    )
    gw_replay.add_argument(
        "--replay-errors",
        action="store_true",
        help="high-fidelity replay: also replay incomplete/retry exchanges by raising the recorded "
        "upstream error after its recorded latency (implies keeping incomplete exchanges)",
    )
    gw_replay.add_argument(
        "--pace-wall",
        action="store_true",
        help="high-fidelity wall-clock pacing: serve each recorded response at its recorded request time "
        "(reproduces retry gaps / DSH back-off too); mutually exclusive with --pacing",
    )
    gw_replay.add_argument(
        "--replay-eval",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="run the reward evaluation inside the replay sandbox after the agent finishes "
        "(promotes gw_swe_task recordings to gw_swe_eval_task and backfills eval metadata "
        "from the SWE-rebench instance pool); default on, use --no-replay-eval to skip",
    )
    gw_replay.add_argument(
        "--pool-json",
        type=Path,
        default=None,
        help="SWE-rebench instance pool JSON used to backfill eval metadata for replay-eval "
        "(default: /xc_work/instances_pool.json or /home/xc/xc_work/instances_pool.json)",
    )
    gw_replay.add_argument("--no-verify", action="store_true")
    gw_replay.add_argument("--timeout", type=float, default=None)

    selfcheck = sub.add_parser("selfcheck", help="verify record/replay without a real model")
    selfcheck.add_argument("--work-dir", type=Path, default=None)
    selfcheck.add_argument("--sandbox", choices=("auto", "docker", "local"), default="auto")
    selfcheck.add_argument("--image", default="python:3.12", help="docker image for the agent sandbox")
    selfcheck.add_argument("--keep", action="store_true", help="keep the self-check working directory")
    return parser


def _ensure_uni_agent(command: str) -> None:
    """Make ``uni_agent`` importable without installing the framework.

    The plugin only needs uni-agent's task/agent/tool layer; pointing
    UNI_AGENT_REPO at a checkout is enough because the package is pure Python.
    """
    if command not in {"record", "replay", "selfcheck", "gw-record", "gw-replay"}:
        return
    try:
        import uni_agent  # noqa: F401

        return
    except ImportError:
        pass
    repo = os.environ.get("UNI_AGENT_REPO")
    if repo:
        sys.path.insert(0, repo)
        try:
            import uni_agent  # noqa: F401

            return
        except ImportError as exc:
            raise SystemExit(f"UNI_AGENT_REPO={repo!r} does not provide a usable uni_agent package: {exc}") from exc
    raise SystemExit(
        "uni-agent is not importable. Install uni-agent, or point UNI_AGENT_REPO at a\n"
        "uni-agent checkout (e.g. /home/xc/agent/uni-agent-official)."
    )


def _load_job(path: Path) -> dict[str, Any]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(raw, list):
        raw = {"runs": raw}
    if not isinstance(raw, dict) or not raw.get("runs"):
        raise SystemExit(f"job {path} must be an object with a non-empty 'runs' list")
    specs = []
    seen: set[str] = set()
    for position, entry in enumerate(raw["runs"], 1):
        task = entry.get("task")
        if not isinstance(task, dict) or not task.get("name"):
            raise SystemExit(f"job run #{position}: 'task' must be a mapping with a 'name'")
        run_id = str(entry.get("run_id") or f"run-{position:04d}")
        try:
            validate_run_id(run_id)
        except ValueError as exc:
            raise SystemExit(f"job run #{position}: {exc}") from exc
        if run_id in seen:
            raise SystemExit(f"job run #{position}: duplicate run id {run_id!r}")
        seen.add(run_id)
        specs.append(
            {
                "run_id": run_id,
                "task_config": task,
                "model_name": entry.get("model_name", raw.get("model_name")),
                "timeout_s": entry.get("timeout_s", raw.get("timeout_s")),
            }
        )
    return {
        "specs": specs,
        "imports": list(raw.get("imports") or []),
        "model_name": raw.get("model_name"),
    }


def _load_parquet(path: Path, model_name: str | None, timeout_s: float | None) -> dict[str, Any]:
    """Build run specs from a real validation parquet (prompt + extra_info.tools_kwargs.task).

    Rows are the same shape the training framework consumes; task defaults
    (agent/sandbox) come from the framework's task-config YAML via
    ``--task-config-path``, not from the plugin.
    """
    import ast

    import pyarrow.parquet as pq

    table = pq.read_table(path)
    specs = []
    for position, row in enumerate(table.to_pylist(), 1):
        extra = row.get("extra_info")
        if isinstance(extra, str):
            extra = ast.literal_eval(extra)
        task = ((extra or {}).get("tools_kwargs") or {}).get("task")
        if not isinstance(task, dict) or not task.get("name"):
            raise SystemExit(f"{path}:{position}: row needs extra_info.tools_kwargs.task with a 'name'")
        if row.get("prompt") is not None:
            task = {**task, "prompt": row["prompt"]}
        meta = task.get("metadata") or {}
        base = str(meta.get("instance_id") or task.get("name") or f"run-{position:04d}")
        run_id = re.sub(r"[^A-Za-z0-9._-]+", "-", base).strip("-") or f"run-{position:04d}"
        specs.append(
            {
                "run_id": run_id,
                "task_config": task,
                "model_name": model_name,
                "timeout_s": timeout_s,
            }
        )
    if not specs:
        raise SystemExit(f"parquet {path} contains no rows")
    return {"specs": specs, "imports": [], "model_name": model_name}


def _load_dataset(path: Path, model_name: str | None, timeout_s: float | None) -> dict[str, Any]:
    """One run per JSONL row in the uni-agent inference dataset shape."""
    specs = []
    for position, line in enumerate(
        (line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()), 1
    ):
        row = json.loads(line)
        task = ((row.get("extra_info") or {}).get("tools_kwargs") or {}).get("task")
        if not isinstance(task, dict) or not task.get("name"):
            raise SystemExit(f"{path}:{position}: row needs extra_info.tools_kwargs.task with a 'name'")
        if row.get("prompt") is not None:
            task = {**task, "prompt": row["prompt"]}
        specs.append(
            {
                "run_id": f"run-{position:04d}",
                "task_config": task,
                "model_name": model_name,
                "timeout_s": timeout_s,
            }
        )
    if not specs:
        raise SystemExit(f"dataset {path} contains no rows")
    return {"specs": specs, "imports": [], "model_name": model_name}


def _import_modules(names: list[str]) -> None:
    for name in names:
        importlib.import_module(name)


def _make_sampler(args: argparse.Namespace, metrics_dir: Path) -> SystemSampler:
    """Build the SystemSampler, enabling the AgentEnv resource probe when asked."""
    probe = None
    if getattr(args, "resource_probe", False):
        api = AenvApi(base_url=getattr(args, "aenv_api_url", None), api_key=getattr(args, "aenv_api_key", None))
        probe = ResourceProbe(
            cgroup_base=getattr(args, "cgroup_base", None),
            api=api,
            owner_tag=getattr(args, "sandbox_tag", None),
        )
    return SystemSampler(metrics_dir / "system.jsonl", args.metrics_interval, probe=probe)


def _auto_report(
    args: argparse.Namespace,
    *,
    mode: str,
    recording_id: str,
    recordings_dir: Path,
    log_root: Path,
    metrics_dir: Path,
    report_dir: Path,
    outcomes: list[Any],
    sandbox_tag: str | None = None,
    replay_report: dict[str, Any] | None = None,
) -> None:
    """Generate data/figures/README at the end of a gw-record/gw-replay run."""
    try:
        from .auto_report import generate_report
    except Exception as exc:  # pragma: no cover - report is best effort
        print(f"WARNING: auto report skipped: {exc}", file=sys.stderr)
        return
    recording_for_replay = None
    host_metrics_dir = getattr(args, "host_metrics_dir", None)
    if mode == "replay":
        rec_analysis = recordings_dir / recording_id / "analysis"
        if rec_analysis.is_dir():
            recording_for_replay = rec_analysis
        if host_metrics_dir is None:
            host_metrics_dir = recordings_dir / recording_id / "analysis" / "data"
    try:
        readme = generate_report(
            mode=mode,
            recording_id=recording_id,
            recordings_dir=recordings_dir,
            log_root=log_root,
            metrics_dir=metrics_dir,
            report_dir=report_dir,
            outcomes=outcomes,
            sandbox_tag=sandbox_tag,
            replay_report=replay_report,
            recording_for_replay=recording_for_replay,
            host_metrics_dir=host_metrics_dir,
        )
        print(f"report: {readme}")
    except Exception as exc:  # report must never fail the run
        import traceback

        traceback.print_exc()
        print(f"WARNING: auto report failed: {exc}", file=sys.stderr)


def _merge_trajectory_detail(
    mode: str,
    summary: dict[str, Any],
    outcomes: list[Any],
    record_runs_dir: Path | None,
    *,
    recording: Any = None,
) -> dict[str, Any]:
    """Enrich the outcome-level summary with latency / inter-turn detail.

    Record mode: recompute from the finalized exchange records + response blobs
    (model latency, TTFT, decode span, inter-turn gap, tokens, tool names).
    Replay mode: use the boundary serving timeline captured during the run.
    """
    from .collector.trajectory import summarize_exchange_records

    timelines = [getattr(o, "timeline", None) or [] for o in outcomes]
    if mode == "replay":
        if any(timelines):
            summary.update(summarize_replay_timeline(timelines))
        elif recording is not None:
            # No server timeline (e.g. very old callers): report the recorded model latency only.
            pass
        return summary
    # record mode: walk the recording runs if available
    per_run: list[dict[str, Any]] = []
    if record_runs_dir is not None and Path(record_runs_dir).is_dir():
        for d in sorted(p for p in Path(record_runs_dir).iterdir() if p.is_dir()):
            ex_path = d / "exchanges.jsonl"
            if not ex_path.is_file():
                continue
            records = []
            for line in ex_path.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
            for r in records:
                idx = r.get("index")
                if isinstance(idx, int):
                    cpath = d / "blobs" / f"resp-{idx:06d}.chunks.json"
                    if cpath.is_file():
                        try:
                            r["_chunks"] = json.loads(cpath.read_text(encoding="utf-8"))
                        except (OSError, json.JSONDecodeError):
                            pass

            def _read_blob(index: int, _d: Path = d) -> bytes:
                return (_d / "blobs" / f"resp-{index:06d}.bin").read_bytes()

            try:
                per_run.append(summarize_exchange_records(records, read_blob=_read_blob))
            except Exception:
                per_run.append(summarize_exchange_records(records))
    if per_run:
        from .collector.trajectory import aggregate_runs

        detail = aggregate_runs("record", per_run)
        for key in (
            "model_latency_ms",
            "model_wall_ms",
            "ttft_ms",
            "decode_ms",
            "inter_turn_gap_ms",
            "tokens",
            "tool_call_names",
            "finish_reasons",
            "tool_calls_per_turn",
        ):
            if key in detail:
                summary[key] = detail[key]
    return summary


async def _cmd_report(args: argparse.Namespace) -> int:
    tags: dict[str, Path] = {}
    for tag in args.tags:
        cand = Path(tag)
        if cand.is_file():
            tags[tag] = cand
            continue
        if args.metrics_root is not None:
            tags[tag] = args.metrics_root / tag / "summary.json"
            continue
        if cand.is_dir():
            tags[tag] = cand / "summary.json"
        else:
            tags[tag] = cand / "summary.json"
    cmp = build_comparison(tags)
    text = (
        json.dumps(cmp, indent=2, ensure_ascii=False, default=str) + "\n"
        if args.format == "json"
        else comparison_markdown(cmp)
    )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
        print(f"report: {args.out}")
    else:
        print(text, end="")
    return 0


_HOST_SAMPLE_FILES = ("system.jsonl", "resources.jsonl", "per_sandbox.jsonl", "cgroup_slots.jsonl")


async def _cmd_merge_metrics(args: argparse.Namespace) -> int:
    """Merge a host-side collector summary (113) into the xc-side summary.json.

    When the resource probe runs on the AgentEnv host (where cgroup/firecracker
    data is real) instead of inside the runner sandbox, drop its
    ``collector_summary.json`` into the xc metrics: the host's ``system`` and
    ``resources`` replace the runner-side placeholders. The raw JSONL samples
    under the host summary's directory are copied next to summary.json unless
    ``--no-out-dir`` is given.
    """
    import shutil

    summary_path = Path(args.summary)
    host_path = Path(args.host_summary)
    if not summary_path.is_file():
        print(f"ERROR: summary not found: {summary_path}", file=sys.stderr)
        return 1
    if not host_path.is_file():
        print(f"ERROR: host summary not found: {host_path}", file=sys.stderr)
        return 1
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    host = json.loads(host_path.read_text(encoding="utf-8"))
    for key in ("system", "resources"):
        if host.get(key) is not None:
            summary[key] = host[key]
    if "host" in host:
        summary.setdefault("collector_host", {})["host"] = host["host"]
        summary["collector_host"]["tag"] = host.get("tag")
        summary["collector_host"]["host_summary"] = str(host_path)
    out_path = Path(args.out) if args.out else summary_path
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
    copied = []
    if not args.no_out_dir:
        src_dir = host_path.parent
        dst_dir = out_path.parent
        for name in _HOST_SAMPLE_FILES:
            src = src_dir / name
            if src.is_file():
                shutil.copy2(src, dst_dir / name)
                copied.append(name)
    res = summary.get("resources") or {}
    ov = res.get("oversub") or {}
    print(
        f"merged host metrics into {out_path}: sandboxes_max={(ov.get('sandbox_count') or {}).get('max')} "
        f"copied={copied}"
    )
    return 0


async def _cmd_record(args: argparse.Namespace) -> int:
    from . import runner
    from .store import RecordingWriter

    sources = [x for x in (args.job, args.dataset, getattr(args, "parquet", None)) if x]
    if len(sources) != 1:
        raise SystemExit("provide exactly one of --job, --dataset or --parquet")
    if args.job:
        job = _load_job(args.job)
    elif args.dataset:
        job = _load_dataset(args.dataset, args.model_name, args.timeout)
    else:
        job = _load_parquet(args.parquet, args.model_name, args.timeout)
    _import_modules(job["imports"])

    specs = [
        runner.RunSpec(
            run_id=spec["run_id"],
            task_config=spec["task_config"],
            model_name=spec["model_name"],
            timeout_s=spec["timeout_s"],
        )
        for spec in job["specs"]
    ]
    recording_id = args.recording_id or datetime.now().strftime("rec-%Y%m%d-%H%M%S")
    manifest = Manifest.new(recording_id, uni_agent_commit=runner.uni_agent_commit(), plugin_version=__version__)
    try:
        writer = RecordingWriter(args.recordings_dir, recording_id, manifest)
    except FileExistsError as exc:
        raise SystemExit(f"ERROR: {exc}; use a different --recording-id or remove the old directory") from exc
    metrics_dir = args.metrics_dir or (args.recordings_dir / recording_id / "metrics")
    sampler: SystemSampler | None = None
    async with contextlib.AsyncExitStack() as stack:
        if not args.no_metrics:
            sampler = await stack.enter_async_context(_make_sampler(args, metrics_dir))
        outcomes = await runner.record_runs(
            specs,
            writer=writer,
            upstream_base=args.upstream,
            auth_token=os.environ.get("UNI_REPLAY_UPSTREAM_TOKEN"),
            boundary_token=args.boundary_token,
            host=args.host,
            port=args.port,
            log_root=args.log_root,
            concurrency=args.concurrency,
            upstream_timeout=args.upstream_timeout,
            run_notes={"imports": job["imports"]},
            agent_host=args.agent_host,
            agent_port=args.agent_port,
        )
    manifest_path = writer.finalize({outcome.run_id: outcome for outcome in outcomes})

    print(f"recording: {manifest_path}")
    for outcome in outcomes:
        stats = outcome.boundary_stats or {}
        status = "ok" if outcome.error is None else f"error: {outcome.error}"
        print(
            f"  {outcome.run_id}: reward={outcome.reward} finished={outcome.finished} "
            f"exchanges={stats.get('exchanges', 0)} ({status})"
        )
        if stats.get("error_responses"):
            print(
                f"WARNING: {outcome.run_id}: {stats['error_responses']} model response(s) had "
                "HTTP >= 400; check the upstream settings/token — they are recorded and will be "
                "replayed as-is",
                file=sys.stderr,
            )
    incomplete = [o for o in outcomes if (o.boundary_stats or {}).get("incomplete")]
    if incomplete:
        print(
            f"ERROR: {len(incomplete)} run(s) have incomplete exchanges; the recording is marked incomplete",
            file=sys.stderr,
        )
        return 1
    # Manifest-level completeness covers exchanges that were lost before the
    # stats could count them (cancellation, persistence failure): fail closed.
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if sampler is not None:
        summary = build_summary(
            "record",
            recording_id=recording_id,
            system=summarize_samples(sampler.samples),
            trajectory=_merge_trajectory_detail(
                "record",
                summarize_trajectory("record", outcomes, run_summaries=manifest_data.get("runs", [])),
                outcomes,
                args.recordings_dir / recording_id / "runs",
            ),
        )
        resources = sampler.resource_summary()
        if resources is not None:
            summary["resources"] = resources
        dsh = summarize_dsh_sessions_dir(args.log_root)
        if dsh.get("files"):
            summary["trajectory"]["dsh_sessions"] = {k: v for k, v in dsh.items() if k != "sessions"}
        write_summary(metrics_dir / "summary.json", summary)
        print(f"metrics: {metrics_dir} ({len(sampler.samples)} samples)")
        if resources is not None:
            print(
                f"resources: cgroup_samples={resources.get('samples')} sandboxes={len(resources.get('sandboxes') or [])}"
            )
    if not manifest_data.get("complete"):
        print(
            "ERROR: the recording is marked incomplete (lost or half-persisted exchanges); it cannot be replayed",
            file=sys.stderr,
        )
        return 1
    return 0


async def _cmd_replay(args: argparse.Namespace) -> int:
    from . import runner
    from .store import Recording

    recording = await asyncio.to_thread(
        Recording.load,
        args.recordings_dir,
        args.recording_id,
        verify=not args.no_verify,
        allow_incomplete=args.allow_incomplete,
    )
    for run_id in recording.run_ids():
        _import_modules(recording.run_meta(run_id).notes.get("imports") or [])

    metrics_dir = args.metrics_dir or (args.log_root / f"metrics-{args.recording_id}")
    sampler: SystemSampler | None = None
    async with contextlib.AsyncExitStack() as stack:
        if not args.no_metrics:
            sampler = await stack.enter_async_context(_make_sampler(args, metrics_dir))
        outcomes, run_map = await runner.replay_runs(
            recording,
            run_ids=args.runs,
            replicas=args.replicas,
            host=args.host,
            port=args.port,
            log_root=args.log_root,
            concurrency=args.concurrency,
            timeout_s=args.timeout,
            boundary_token=args.boundary_token,
            agent_host=args.agent_host,
            agent_port=args.agent_port,
            pacing=args.pacing,
            relocate=dict(pair.split(":", 1) for pair in args.relocate or []),
        )

    report: dict[str, Any] = {
        "recording_id": recording.recording_id,
        "run_map": run_map,
        "runs": [],
        "passed": True,
    }
    for outcome in outcomes:
        recorded = recording.outcome(run_map[outcome.run_id])
        diffs = runner.compare_outcomes(recorded, outcome)
        report["runs"].append(
            {
                "run_id": outcome.run_id,
                "reward": outcome.reward,
                "recorded_reward": recorded.reward if recorded else None,
                "finished": outcome.finished,
                "recorded_finished": recorded.finished if recorded else None,
                "matched": (outcome.boundary_stats or {}).get("matched", 0),
                "total": (outcome.boundary_stats or {}).get("total", 0),
                "remaining": (outcome.boundary_stats or {}).get("remaining", 0),
                "misses": (outcome.boundary_stats or {}).get("misses", 0),
                "skipped_retries": (outcome.boundary_stats or {}).get("skipped_retries", 0),
                "error": outcome.error,
                "wall_s": outcome.wall_s,
                "extra_info": outcome.extra_info,
                "diffs": diffs,
            }
        )
        if diffs:
            report["passed"] = False
    walls = [o.wall_s for o in outcomes]
    report["summary"] = {
        "runs": len(outcomes),
        "succeeded": sum(1 for o in outcomes if o.error is None),
        "p50_wall_s": _percentile(walls, 0.50),
        "p95_wall_s": _percentile(walls, 0.95),
        "p99_wall_s": _percentile(walls, 0.99),
    }
    if sampler is not None:
        trajectory = _merge_trajectory_detail(
            "replay",
            summarize_trajectory("replay", outcomes),
            outcomes,
            None,
            recording=recording,
        )
        report["metrics"] = build_summary(
            "replay",
            recording_id=recording.recording_id,
            system=summarize_samples(sampler.samples),
            trajectory=trajectory,
        )
        resources = sampler.resource_summary()
        if resources is not None:
            report["metrics"]["resources"] = resources
        dsh = summarize_dsh_sessions_dir(args.log_root)
        if dsh.get("files"):
            trajectory["dsh_sessions"] = {k: v for k, v in dsh.items() if k != "sessions"}
        write_summary(metrics_dir / "summary.json", report["metrics"])
        print(f"metrics: {metrics_dir} ({len(sampler.samples)} samples)")

    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
        print(f"replay report: {args.out}")
    for run in report["runs"]:
        status = "ok" if not run["diffs"] else "MISMATCH"
        print(
            f"  {run['run_id']}: reward={run['reward']} (recorded {run['recorded_reward']}) "
            f"matched={run['matched']}/{run['total']} [{status}]"
        )
        for diff in run["diffs"]:
            print(f"    - {diff}")
    summary = report["summary"]
    print(
        f"  summary: {summary['succeeded']}/{summary['runs']} ok, "
        f"wall p50={summary['p50_wall_s']:.2f}s p95={summary['p95_wall_s']:.2f}s "
        f"p99={summary['p99_wall_s']:.2f}s"
    )
    return 0 if report["passed"] else 1


def _verify_against_recording(recording, report: dict[str, Any]) -> dict[str, list[str]]:
    """Deep-diff every replay report entry against the recorded run."""
    results: dict[str, list[str]] = {}
    run_map = report.get("run_map") or {}
    for run in report.get("runs", []):
        diffs: list[str] = list(run.get("diffs") or [])
        recorded_id = run_map.get(run.get("run_id"), run.get("run_id"))
        recorded = recording.outcome(recorded_id) if recorded_id else None
        if recorded is None:
            diffs.append(f"no recorded outcome for {recorded_id!r}")
        else:
            if run.get("reward") != recorded.reward:
                diffs.append(f"reward: recording={recorded.reward!r} report={run.get('reward')!r}")
            if run.get("finished") != recorded.finished:
                diffs.append(f"finished: recording={recorded.finished!r} report={run.get('finished')!r}")
            if run.get("extra_info") != recorded.extra_info:
                diffs.append("extra_info differs between recording and replay report")
        results[run.get("run_id", "?")] = diffs
    return results


async def _cmd_verify(args: argparse.Namespace) -> int:
    from .store import Recording

    recording = await asyncio.to_thread(
        Recording.load,
        args.recordings_dir,
        args.recording_id,
        verify=not args.no_verify,
        allow_incomplete=args.allow_incomplete,
    )
    report = json.loads(args.report.read_text(encoding="utf-8"))
    if report.get("recording_id") != recording.recording_id:
        print(
            f"ERROR: report is for recording {report.get('recording_id')!r}, not {recording.recording_id!r}",
            file=sys.stderr,
        )
        return 1
    results = _verify_against_recording(recording, report)
    failed = False
    for run_id, diffs in results.items():
        status = "ok" if not diffs else "MISMATCH"
        print(f"  {run_id}: [{status}]")
        for diff in diffs:
            print(f"    - {diff}")
        failed = failed or bool(diffs)
    return 1 if failed else 0


def runner_commit() -> str | None:
    from . import runner

    return runner.uni_agent_commit()


def _gateway_chat_template_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if getattr(args, "enable_thinking", False):
        kwargs["enable_thinking"] = True
    if getattr(args, "reasoning_effort", None):
        kwargs["reasoning_effort"] = args.reasoning_effort
    return kwargs


def _session_sampling_params(args: argparse.Namespace) -> dict[str, Any]:
    """Session default sampling params; omitted keys let the agent/framework decide."""
    params: dict[str, Any] = {}
    if getattr(args, "session_temperature", None) is not None:
        params["temperature"] = args.session_temperature
    if getattr(args, "session_max_tokens", None) is not None:
        params["max_tokens"] = args.session_max_tokens
    return params


async def _cmd_gw_record(args: argparse.Namespace) -> int:
    from . import gateway as gw
    from .store import RecordingWriter

    if bool(args.job) == bool(args.dataset):
        raise SystemExit("provide exactly one of --job or --dataset")
    job = _load_job(args.job) if args.job else _load_dataset(args.dataset, args.model_name, args.timeout)
    _import_modules(job["imports"])
    specs = [
        gw.GatewayRunSpec(
            run_id=spec["run_id"],
            task_config=spec["task_config"],
            model_name=spec["model_name"],
            timeout_s=spec["timeout_s"],
        )
        for spec in job["specs"]
    ]
    recording_id = args.recording_id or datetime.now().strftime("gw-rec-%Y%m%d-%H%M%S")
    sandbox_tag = getattr(args, "sandbox_tag", None) or recording_id
    manifest = Manifest.new(recording_id, uni_agent_commit=runner_commit(), plugin_version=__version__)
    writer = RecordingWriter(args.recordings_dir, recording_id, manifest)
    metrics_dir = args.metrics_dir or (args.recordings_dir / recording_id / "metrics")
    sampler: SystemSampler | None = None
    async with contextlib.AsyncExitStack() as stack:
        if not args.no_metrics:
            sampler = await stack.enter_async_context(_make_sampler(args, metrics_dir))
        outcomes = await gw.record_runs_gateway(
            specs,
            writer=writer,
            upstream_base=args.upstream,
            model_name=args.model_name or job.get("model_name") or "deepseek-v4-flash",
            tokenizer_path=args.tokenizer,
            tool_parser_name=args.tool_parser,
            hf_model_type=args.hf_model_type,
            apply_chat_template_kwargs=_gateway_chat_template_kwargs(args),
            bind_address=args.bind_address,
            log_root=args.log_root,
            concurrency=args.concurrency,
            upstream_timeout=args.upstream_timeout,
            session_sampling_params=_session_sampling_params(args),
            run_notes={"imports": job["imports"], "mode": "gateway"},
            sandbox_tag=sandbox_tag,
            task_config_path=getattr(args, "task_config_path", None),
        )
    manifest_path = writer.finalize({outcome.run_id: outcome for outcome in outcomes})
    print(f"recording: {manifest_path}")
    for outcome in outcomes:
        stats = outcome.boundary_stats or {}
        status = "ok" if outcome.error is None else f"error: {outcome.error}"
        print(
            f"  {outcome.run_id}: reward={outcome.reward} finished={outcome.finished} "
            f"exchanges={stats.get('exchanges', outcome.exchange_count)} ({status})"
        )
    if sampler is not None:
        summary = build_summary(
            "record",
            recording_id=recording_id,
            system=summarize_samples(sampler.samples),
            trajectory=_merge_trajectory_detail(
                "record",
                summarize_trajectory("record", outcomes),
                outcomes,
                args.recordings_dir / recording_id / "runs",
            ),
        )
        resources = sampler.resource_summary()
        if resources is not None:
            summary["resources"] = resources
        dsh = summarize_dsh_sessions_dir(args.log_root)
        if dsh.get("files"):
            summary["trajectory"]["dsh_sessions"] = {k: v for k, v in dsh.items() if k != "sessions"}
        write_summary(metrics_dir / "summary.json", summary)
        print(f"metrics: {metrics_dir} ({len(sampler.samples)} samples)")
    if not getattr(args, "no_report", False):
        report_dir = getattr(args, "report_dir", None) or (args.recordings_dir / recording_id / "analysis")
        _auto_report(
            args,
            mode="record",
            recording_id=recording_id,
            recordings_dir=args.recordings_dir,
            log_root=args.log_root,
            metrics_dir=metrics_dir,
            report_dir=report_dir,
            outcomes=outcomes,
            sandbox_tag=sandbox_tag,
        )
    return 0 if all(o.error is None for o in outcomes) else 1


async def _cmd_gw_replay(args: argparse.Namespace) -> int:
    from . import gateway as gw
    from . import runner
    from .store import Recording

    recording = await asyncio.to_thread(
        Recording.load,
        args.recordings_dir,
        args.recording_id,
        verify=not args.no_verify,
        allow_incomplete=args.allow_incomplete or args.replay_errors,
        include_incomplete=args.replay_errors,
    )
    for run_id in recording.run_ids():
        _import_modules(recording.run_meta(run_id).notes.get("imports") or [])
    sandbox_tag = getattr(args, "sandbox_tag", None) or f"{args.recording_id}-replay"
    metrics_dir = args.metrics_dir or (args.log_root / f"metrics-{args.recording_id}")
    sampler: SystemSampler | None = None
    async with contextlib.AsyncExitStack() as stack:
        if not args.no_metrics:
            sampler = await stack.enter_async_context(_make_sampler(args, metrics_dir))
        outcomes, run_map = await gw.replay_runs_gateway(
            recording,
            run_ids=args.runs,
            replicas=args.replicas,
            tokenizer_path=args.tokenizer,
            tool_parser_name=args.tool_parser,
            hf_model_type=args.hf_model_type,
            apply_chat_template_kwargs=_gateway_chat_template_kwargs(args),
            bind_address=args.bind_address,
            log_root=args.log_root,
            concurrency=args.concurrency,
            timeout_s=args.timeout,
            pacing=args.pacing,
            pacing_max_s=args.pacing_max_s,
            replay_errors=args.replay_errors,
            pace_wall=args.pace_wall,
            replay_eval=getattr(args, "replay_eval", True),
            pool_path=getattr(args, "pool_json", None),
            session_sampling_params=_session_sampling_params(args),
            sandbox_tag=sandbox_tag,
            task_config_path=getattr(args, "task_config_path", None),
        )
    report: dict[str, Any] = {"recording_id": recording.recording_id, "run_map": run_map, "runs": [], "passed": True}
    replay_eval = bool(getattr(args, "replay_eval", True))
    for outcome in outcomes:
        recorded = recording.outcome(run_map[outcome.run_id])
        diffs = runner.compare_outcomes(recorded, outcome)
        rec_task = recording.run_meta(run_map[outcome.run_id]).task_config or {}
        rec_name = rec_task.get("name")
        eval_info = (outcome.extra_info or {}).get("eval")
        if replay_eval and rec_name != "gw_swe_eval_task":
            # recorded reward came from the agent-only task (reward = finished);
            # the replayed reward is now the eval result, so do not flag the
            # semantic change itself as a mismatch - the eval result is reported
            # separately under extra_info.eval / eval fields.
            diffs = [d for d in diffs if not d.startswith(("reward:", "accuracy:"))]
        report["runs"].append(
            {
                "run_id": outcome.run_id,
                "reward": outcome.reward,
                "recorded_reward": recorded.reward if recorded else None,
                "finished": outcome.finished,
                "recorded_finished": recorded.finished if recorded else None,
                "matched": (outcome.boundary_stats or {}).get("matched", 0),
                "total": (outcome.boundary_stats or {}).get("total", 0),
                "remaining": (outcome.boundary_stats or {}).get("remaining", 0),
                "misses": (outcome.boundary_stats or {}).get("misses", 0),
                "skipped_retries": (outcome.boundary_stats or {}).get("skipped_retries", 0),
                "error": outcome.error,
                "wall_s": outcome.wall_s,
                "extra_info": outcome.extra_info,
                "timeline": outcome.timeline,
                "eval": eval_info,
                "recorded_task": rec_name,
                "diffs": diffs,
            }
        )
        if diffs:
            report["passed"] = False
    if sampler is not None:
        trajectory = _merge_trajectory_detail(
            "replay", summarize_trajectory("replay", outcomes), outcomes, None, recording=recording
        )
        report["metrics"] = build_summary(
            "replay",
            recording_id=recording.recording_id,
            system=summarize_samples(sampler.samples),
            trajectory=trajectory,
        )
        resources = sampler.resource_summary()
        if resources is not None:
            report["metrics"]["resources"] = resources
        write_summary(metrics_dir / "summary.json", report["metrics"])
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")
        print(f"replay report: {args.out}")
    if not getattr(args, "no_report", False):
        report_dir = getattr(args, "report_dir", None) or (args.log_root / f"analysis-{args.recording_id}")
        _auto_report(
            args,
            mode="replay",
            recording_id=args.recording_id,
            recordings_dir=args.recordings_dir,
            log_root=args.log_root,
            metrics_dir=metrics_dir,
            report_dir=report_dir,
            outcomes=outcomes,
            sandbox_tag=sandbox_tag,
            replay_report=report,
        )
    for run in report["runs"]:
        status = "ok" if not run["diffs"] else "MISMATCH"
        print(
            f"  {run['run_id']}: reward={run['reward']} (recorded {run['recorded_reward']}) "
            f"matched={run['matched']}/{run['total']} [{status}]"
        )
        for diff in run["diffs"]:
            print(f"    - {diff}")
    return 0 if report["passed"] else 1


async def _cmd_selfcheck(args: argparse.Namespace) -> int:
    from . import selfcheck

    return await selfcheck.run(sandbox=args.sandbox, image=args.image, work_dir=args.work_dir, keep=args.keep)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    _ensure_uni_agent(args.command)
    if args.command == "record":
        return asyncio.run(_cmd_record(args))
    if args.command == "replay":
        return asyncio.run(_cmd_replay(args))
    if args.command == "selfcheck":
        return asyncio.run(_cmd_selfcheck(args))
    if args.command == "verify":
        return asyncio.run(_cmd_verify(args))
    if args.command == "report":
        return asyncio.run(_cmd_report(args))
    if args.command == "merge-metrics":
        return asyncio.run(_cmd_merge_metrics(args))
    if args.command == "gw-record":
        return asyncio.run(_cmd_gw_record(args))
    if args.command == "gw-replay":
        return asyncio.run(_cmd_gw_replay(args))
    return 2
