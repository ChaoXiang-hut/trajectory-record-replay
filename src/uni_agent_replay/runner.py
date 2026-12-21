"""Drive real uni-agent tasks with the model endpoint pointed at a boundary.

This is the only uni-agent-aware module of the plugin (besides ``smoke``): it
resolves task configs through the public ``TaskConfigResolver``/``get_task``
APIs, injects the per-run boundary URL through ``runtime_model`` exactly the
way ``examples/inference/parallel_infer_api.py`` does, and records outcomes.
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import logging
import subprocess
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from .models import RunMeta, RunOutcome, now_iso
from .server import RecordBoundary, ReplayBoundary
from .store import Recording, RecordingWriter

logger = logging.getLogger(__name__)

#: Placeholder sent by agents to the boundary; the real upstream token lives
#: only in the record process memory and is injected when forwarding upstream.
API_KEY_PLACEHOLDER = "replay-boundary"


def resolve_agent_endpoint(
    boundary_base: str,
    task_config: Mapping[str, Any] | None = None,
    *,
    agent_host: str | None = None,
    agent_port: int | None = None,
) -> str:
    """The base URL agents use to reach the boundary.

    Explicit ``agent_host`` / ``agent_port`` win. Otherwise an ``agentenv``
    sandbox with ``sandbox_kwargs.proxy_port`` rewrites the port — the same
    contract the framework's task_runner applies to its Gateway session
    endpoint, so task configs built for the Gateway path keep working here.
    Otherwise the boundary's own address is used as-is.
    """
    url = urlparse(boundary_base)
    host = agent_host or url.hostname or "127.0.0.1"
    if agent_port is None and task_config is not None:
        sandbox = task_config.get("sandbox")
        if isinstance(sandbox, dict) and sandbox.get("provider") == "agentenv":
            kwargs = sandbox.get("sandbox_kwargs")
            proxy_port = kwargs.get("proxy_port") if isinstance(kwargs, dict) else None
            if isinstance(proxy_port, int) and not isinstance(proxy_port, bool):
                agent_port = proxy_port
    port = agent_port or url.port
    if port is None:
        raise ValueError(f"boundary base URL carries no port: {boundary_base!r}")
    host_part = f"[{host}]" if ":" in host else host
    return f"{url.scheme}://{host_part}:{port}"


def inject_docker_host_gateway(task_config: dict[str, Any], agent_host: str | None) -> dict[str, Any]:
    """Make the boundary reachable from inside a Docker sandbox.

    When agents run inside the sandbox and reach the boundary via
    ``host.docker.internal``, the container needs the host-gateway route;
    uni-agent's public ``DockerSandbox.run_args`` accepts it, so the flag is
    injected without touching uni-agent. The input config is never mutated
    (stored recording configs must stay identical between record and replay).
    """
    if agent_host != "host.docker.internal":
        return task_config
    sandbox = task_config.get("sandbox")
    if not isinstance(sandbox, dict) or sandbox.get("provider") != "docker":
        return task_config
    config = json.loads(json.dumps(task_config))
    kwargs = config["sandbox"].setdefault("sandbox_kwargs", {})
    run_args = kwargs.setdefault("run_args", [])
    flag = "--add-host=host.docker.internal:host-gateway"
    if flag not in run_args:
        run_args.append(flag)
    return config


@dataclass
class RunSpec:
    """One episode to run: a model-free task config plus run identity."""

    run_id: str
    task_config: dict[str, Any]
    model_name: str | None = None
    timeout_s: float | None = None


def resolve_agent_name(task_config: Mapping[str, Any]) -> str | None:
    agent = task_config.get("agent")
    if isinstance(agent, Mapping):
        name = agent.get("name")
        if isinstance(name, str):
            return name
    return None


def uni_agent_commit() -> str | None:
    """Best-effort commit of the uni-agent checkout that is importable."""
    try:
        import uni_agent

        repo = Path(uni_agent.__file__).resolve().parents[1]
        proc = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode == 0:
            return proc.stdout.strip()
    except Exception:
        logger.debug("could not resolve the uni-agent commit", exc_info=True)
    return None


_DSH_SESSIONS_GLOB = "/tmp/dsh-home/sessions/*/*/session.jsonl"


class _TraceCollectingSandbox:
    """Async-CM proxy that downloads DSH session logs before the sandbox stops.

    The plugin must not modify uni-agent, so it wraps the sandbox produced by
    ``task.build_sandbox()`` on the instance: every attribute delegates to the
    real sandbox, and ``__aexit__`` copies plaintext DSH ``session.jsonl``
    traces into the run log directory right before teardown.
    """

    def __init__(self, sandbox: Any, dest_dir: Path) -> None:
        self._sandbox = sandbox
        self._dest_dir = dest_dir

    async def __aenter__(self) -> Any:
        await self._sandbox.__aenter__()
        return self._sandbox

    async def __aexit__(self, *exc: Any) -> Any:
        try:
            await _collect_dsh_sessions(self._sandbox, self._dest_dir)
        except Exception:  # telemetry must never fail the episode
            logger.debug("could not collect DSH session logs", exc_info=True)
        return await self._sandbox.__aexit__(*exc)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._sandbox, name)


async def _collect_dsh_sessions(sandbox: Any, dest_dir: Path) -> None:
    """Copy ``/tmp/dsh-home/sessions/*/*/session.jsonl`` out of the sandbox."""
    script = (
        "for f in " + _DSH_SESSIONS_GLOB + "; do "
        '[ -f "$f" ] || continue; '
        "printf '\\n@@DSH_FILE@@%s\\n' \"$f\"; cat \"$f\"; done"
    )
    result = await sandbox.exec_shell(script, timeout=60)
    out = getattr(result, "stdout", "") or ""
    marker = "@@DSH_FILE@@"
    if marker not in out:
        return
    parts = out.split(marker)
    dest_dir.mkdir(parents=True, exist_ok=True)
    for part in parts[1:]:
        header, _, body = part.partition("\n")
        path = header.strip()
        if not path or not body.strip():
            continue
        name = "__".join(p for p in path.split("/") if p and p not in ("tmp", "dsh-home", "sessions"))
        target = dest_dir / (name if name.endswith(".jsonl") else name + ".session.jsonl")
        if not target.name.endswith(".jsonl"):
            target = dest_dir / (target.name + ".session.jsonl")
        target.write_text(body, encoding="utf-8")


def _install_trace_collector(task: Any, dest_dir: Path) -> None:
    """Wrap ``task.build_sandbox`` so DSH session logs are saved before teardown."""
    original = task.build_sandbox

    def _build_sandbox() -> Any:
        return _TraceCollectingSandbox(original(), dest_dir)

    task.build_sandbox = _build_sandbox


async def run_spec(
    spec: RunSpec, *, base_url: str, log_root: Path | None, api_key: str = API_KEY_PLACEHOLDER
) -> RunOutcome:
    """Resolve and run one task against ``base_url``; never raises."""
    # Imported lazily so the module stays importable (and testable) without
    # a uni-agent checkout; only actually running a task needs the framework.
    from uni_agent.logging import sample_logging
    from uni_agent.tasks import TaskConfigResolver, get_task

    runtime_model: dict[str, Any] = {"base_url": base_url, "api_key": api_key}
    if spec.model_name:
        runtime_model["model_name"] = spec.model_name

    log_path: str | None = None
    if log_root is not None:
        run_dir = Path(log_root) / spec.run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        log_path = str(run_dir / "task.log")

    started = time.time()
    result = None
    error: str | None = None
    try:
        async with sample_logging(spec.run_id, log_path):
            resolved = TaskConfigResolver().resolve(spec.task_config, runtime_model=runtime_model)
            task = get_task(resolved)
            if log_root is not None:
                try:
                    _install_trace_collector(task, Path(log_root) / spec.run_id / "dsh_sessions")
                except Exception:
                    logger.debug("could not wrap build_sandbox for trace collection", exc_info=True)
            if spec.timeout_s is None:
                result = await task.run()
            else:
                result = await asyncio.wait_for(task.run(), timeout=spec.timeout_s)
    except asyncio.TimeoutError:
        error = f"run exceeded the timeout of {spec.timeout_s}s"
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        logger.exception("run %s failed", spec.run_id)
    ended = time.time()
    return RunOutcome(
        run_id=spec.run_id,
        reward=result.reward if result is not None else None,
        accuracy=result.accuracy if result is not None else None,
        finished=result.finished if result is not None else None,
        extra_info=_json_safe(result.extra_info) if result is not None else {},
        error=error,
        started_at=started,
        ended_at=ended,
        wall_s=ended - started,
        log_path=log_path,
        complete=error is None,
    )


def _json_safe(value: Any) -> dict[str, Any]:
    return json.loads(json.dumps(value, default=str))


async def _gather(specs: list[RunSpec], worker) -> list[RunOutcome]:
    return list(await asyncio.gather(*(worker(spec) for spec in specs)))


async def record_runs(
    specs: Iterable[RunSpec],
    *,
    writer: RecordingWriter,
    upstream_base: str,
    auth_token: str | None = None,
    boundary_token: str | None = None,
    host: str = "127.0.0.1",
    port: int = 0,
    log_root: Path | None = None,
    concurrency: int = 1,
    upstream_timeout: float = 600.0,
    run_notes: Mapping[str, Any] | None = None,
    agent_host: str | None = None,
    agent_port: int | None = None,
) -> list[RunOutcome]:
    """Run specs against a real upstream, recording every model exchange.

    An agent finishes as soon as it reads its last response, while the
    boundary handler is still persisting that exchange (promote/fsync/JSONL/
    stats). Boundary stats are therefore only read — and outcomes written —
    after the boundary has drained (stop waits for in-flight handlers), or
    the last exchange would be undercounted.
    """
    boundary = RecordBoundary(
        writer,
        upstream_base,
        auth_token=auth_token,
        boundary_token=boundary_token,
        upstream_timeout=upstream_timeout,
    )
    base = await boundary.start(host, port)
    semaphore = asyncio.Semaphore(max(1, concurrency))
    notes = dict(run_notes or {})

    async def _run_one(spec: RunSpec) -> RunOutcome:
        async with semaphore:
            writer.begin_run(
                RunMeta(
                    run_id=spec.run_id,
                    created_at=now_iso(),
                    task_config=spec.task_config,
                    model_name=spec.model_name,
                    agent_name=resolve_agent_name(spec.task_config),
                    notes=notes,
                )
            )
            effective = dataclasses.replace(spec, task_config=inject_docker_host_gateway(spec.task_config, agent_host))
            agent_base = resolve_agent_endpoint(base, spec.task_config, agent_host=agent_host, agent_port=agent_port)
            return await run_spec(
                effective,
                base_url=f"{agent_base}/rec/{spec.run_id}/v1",
                log_root=log_root,
                api_key=boundary_token or API_KEY_PLACEHOLDER,
            )

    specs = list(specs)
    try:
        outcomes = await _gather(specs, _run_one)
    finally:
        # Graceful shutdown drains in-flight handlers: their post-response
        # persistence and stats are guaranteed done once stop() returns.
        await boundary.stop()

    for spec, outcome in zip(specs, outcomes, strict=True):
        stats = boundary.stats().get(spec.run_id, {})
        outcome.exchange_count = stats.get("exchanges", 0)
        outcome.boundary_stats = dict(stats)
        writer.run(spec.run_id).write_outcome(outcome)
    return outcomes


async def replay_runs(
    recording: Recording,
    *,
    run_ids: Iterable[str] | None = None,
    replicas: int = 1,
    host: str = "127.0.0.1",
    port: int = 0,
    log_root: Path | None = None,
    concurrency: int = 1,
    timeout_s: float | None = None,
    boundary_token: str | None = None,
    agent_host: str | None = None,
    agent_port: int | None = None,
    pacing: bool = False,
    relocate: Mapping[str, str] | None = None,
) -> tuple[list[RunOutcome], dict[str, str]]:
    """Replay recorded runs with the model replaced by the recording.

    Each replay run (including every replica) gets its own URL prefix and its
    own match state over an immutable recording. Returns the outcomes plus the
    replay-run-id -> recorded-run-id mapping used.
    """
    selected = list(run_ids) if run_ids is not None else recording.run_ids()
    unknown = [run_id for run_id in selected if run_id not in recording.run_ids()]
    if unknown:
        raise ValueError(f"unknown recorded run id(s) {unknown}; available: {recording.run_ids()}")
    run_map = build_replay_run_map(selected, replicas)
    specs: list[RunSpec] = []
    for replay_id, recorded_id in run_map.items():
        meta = recording.run_meta(recorded_id)
        specs.append(
            RunSpec(
                run_id=replay_id,
                task_config=meta.task_config,
                model_name=meta.model_name,
                timeout_s=timeout_s,
            )
        )
    if not specs:
        raise ValueError("no runs selected for replay")

    boundary = ReplayBoundary(recording, run_map=run_map, boundary_token=boundary_token, relocate=relocate)
    if pacing:
        boundary.enable_pacing()
    base = await boundary.start(host, port)
    semaphore = asyncio.Semaphore(max(1, concurrency))

    async def _run_one(spec: RunSpec) -> RunOutcome:
        async with semaphore:
            agent_base = resolve_agent_endpoint(base, spec.task_config, agent_host=agent_host, agent_port=agent_port)
            url = f"{agent_base}/rep/{recording.recording_id}/{spec.run_id}/v1"
            effective = dataclasses.replace(spec, task_config=inject_docker_host_gateway(spec.task_config, agent_host))
            outcome = await run_spec(
                effective, base_url=url, log_root=log_root, api_key=boundary_token or API_KEY_PLACEHOLDER
            )
            stats = boundary.stats().get(spec.run_id, {})
            outcome.exchange_count = stats.get("matched", 0)
            outcome.boundary_stats = dict(stats)
            return outcome

    try:
        outcomes = await _gather(specs, _run_one)
        timing = boundary.timing()
        for outcome in outcomes:
            outcome.timeline = timing.get(outcome.run_id, [])
        return outcomes, run_map
    finally:
        await boundary.stop()


def build_replay_run_map(selected: Sequence[str], replicas: int) -> dict[str, str]:
    """Map each replay run id to its recorded run id, refusing collisions.

    Duplicate selections would silently share one match state on the replay
    boundary and eat each other's exchanges; fail loudly instead. (With
    replicas > 1 every run is suffixed uniformly, so synthetic ids cannot
    shadow selected ones; the collision check is kept as defence in depth.)
    """
    if replicas < 1:
        raise ValueError("replicas must be at least 1")
    run_map: dict[str, str] = {}
    for recorded_id in selected:
        for k in range(1, replicas + 1):
            replay_id = recorded_id if replicas == 1 else f"{recorded_id}-r{k}"
            if replay_id in run_map:
                raise ValueError(
                    f"replay run id {replay_id!r} would be used twice (recorded runs "
                    f"{run_map[replay_id]!r} and {recorded_id!r}); remove the duplicate "
                    "selection or rename the colliding run ids"
                )
            run_map[replay_id] = recorded_id
    return run_map


def compare_outcomes(recorded: RunOutcome | None, replayed: RunOutcome) -> list[str]:
    """Human-readable differences that make a replay run count as failed."""
    diffs: list[str] = []
    if recorded is None:
        diffs.append("no recorded outcome for this run")
    else:
        for field_name in ("reward", "accuracy", "finished"):
            expected, actual = getattr(recorded, field_name), getattr(replayed, field_name)
            if expected != actual:
                diffs.append(f"{field_name}: recorded={expected!r} replayed={actual!r}")
    if replayed.error:
        diffs.append(f"error: {replayed.error}")
    stats = replayed.boundary_stats or {}
    if stats.get("remaining"):
        diffs.append(f"{stats['remaining']} recorded exchange(s) never consumed")
    if stats.get("misses"):
        diffs.append(f"{stats['misses']} replay miss(es)")
    return diffs
