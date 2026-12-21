"""Command-line interface: record, replay, and selfcheck."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import importlib
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from . import __version__
from .collector import SystemSampler, build_summary, summarize_samples, summarize_trajectory, write_summary
from .collector.aggregate import percentile as _percentile
from .models import Manifest, validate_run_id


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
    if command not in {"record", "replay", "selfcheck"}:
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


async def _cmd_record(args: argparse.Namespace) -> int:
    from . import runner
    from .store import RecordingWriter

    if bool(args.job) == bool(args.dataset):
        raise SystemExit("provide exactly one of --job or --dataset")
    job = _load_job(args.job) if args.job else _load_dataset(args.dataset, args.model_name, args.timeout)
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
            sampler = await stack.enter_async_context(
                SystemSampler(metrics_dir / "system.jsonl", args.metrics_interval)
            )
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
        write_summary(
            metrics_dir / "summary.json",
            build_summary(
                "record",
                recording_id=recording_id,
                system=summarize_samples(sampler.samples),
                trajectory=summarize_trajectory("record", outcomes, run_summaries=manifest_data.get("runs", [])),
            ),
        )
        print(f"metrics: {metrics_dir} ({len(sampler.samples)} samples)")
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
        Recording.load, args.recordings_dir, args.recording_id, verify=not args.no_verify
    )
    for run_id in recording.run_ids():
        _import_modules(recording.run_meta(run_id).notes.get("imports") or [])

    metrics_dir = args.metrics_dir or (args.log_root / f"metrics-{args.recording_id}")
    sampler: SystemSampler | None = None
    async with contextlib.AsyncExitStack() as stack:
        if not args.no_metrics:
            sampler = await stack.enter_async_context(
                SystemSampler(metrics_dir / "system.jsonl", args.metrics_interval)
            )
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
        report["metrics"] = build_summary(
            "replay",
            recording_id=recording.recording_id,
            system=summarize_samples(sampler.samples),
            trajectory=summarize_trajectory("replay", outcomes),
        )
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
        Recording.load, args.recordings_dir, args.recording_id, verify=not args.no_verify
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
    return 2
