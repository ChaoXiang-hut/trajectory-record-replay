"""Generic SWE-style task used to record real DSH runs on swb-* templates.

Two task names are registered:

* ``gw_swe_task`` — just run the agent in the sandbox and report completion
  (``reward = 1 if finished else 0``); no evaluation (used by the gw50/gw40
  recording jobs).
* ``gw_swe_eval_task`` — same, but when the task config carries SWE-style eval
  metadata (``test_patch``, ``FAIL_TO_PASS``, ``PASS_TO_PASS``, ``base_commit``,
  optional ``test_cmd``) it additionally applies the test patch, runs pytest in
  the sandbox after the agent finishes, and sets ``reward = 1.0`` only when the
  tests resolve (``fail_to_pass`` and ``pass_to_pass`` pass).  ``extra_info``
  records ``eval_execution_time`` (seconds) and ``resolved`` so the collector
  can split an ``eval`` stage out of teardown.

Both tasks wrap the sandbox (on the task instance, never touching uni-agent)
to copy the DSH plaintext session logs out of the sandbox before teardown and
record how long the copy took (``dsh_sessions_copy_ms``) so that telemetry
transfer time can be excluded from wall-time analysis.

Register with ``imports: ["uni_agent_replay.gw_tasks"]`` in a job file.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

from pydantic import Field
from uni_agent.tasks import Task, TaskConfig, TaskResult
from uni_agent.tasks.registry import register_task

logger = logging.getLogger(__name__)

DSH_SESSIONS_GLOB = "/tmp/dsh-home/sessions/*/*/session.jsonl"


def _json_safe(value: Any) -> Any:
    return json.loads(json.dumps(value, default=str))


class _DshSessionCollectingSandbox:
    """Async-CM proxy: copy DSH session.jsonl out of the sandbox before teardown.

    Records how long the copy took (``copy_ms``) so callers can exclude the
    telemetry transfer from wall-time analysis.
    """

    def __init__(self, sandbox: Any, dest_dir: Path) -> None:
        self._sandbox = sandbox
        self._dest_dir = dest_dir
        self.copy_ms: float | None = None
        self.files: list[str] = []

    async def __aenter__(self) -> Any:
        await self._sandbox.__aenter__()
        return self._sandbox

    async def __aexit__(self, *exc: Any) -> Any:
        t0 = time.perf_counter()
        try:
            self.files = await _collect_dsh_sessions(self._sandbox, self._dest_dir)
        except Exception:  # telemetry must never fail the episode
            logger.debug("could not collect DSH session logs", exc_info=True)
        self.copy_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return await self._sandbox.__aexit__(*exc)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._sandbox, name)


async def _collect_dsh_sessions(sandbox: Any, dest_dir: Path) -> list[str]:
    """Copy ``/tmp/dsh-home/sessions/*/*/session.jsonl`` out of the sandbox."""
    script = (
        "for f in " + DSH_SESSIONS_GLOB + "; do "
        '[ -f "$f" ] || continue; '
        'printf \'\\n@@DSH_FILE@@%s\\n\' "$f"; cat "$f"; done'
    )
    result = await sandbox.exec_shell(script, timeout=60)
    out = getattr(result, "stdout", "") or ""
    marker = "@@DSH_FILE@@"
    if marker not in out:
        return []
    dest_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    for part in out.split(marker)[1:]:
        header, _, body = part.partition("\n")
        path = header.strip()
        if not path or not body.strip():
            continue
        name = "__".join(p for p in path.split("/") if p and p not in ("tmp", "dsh-home", "sessions"))
        target = dest_dir / (name if name.endswith(".jsonl") else name + ".session.jsonl")
        target.write_text(body, encoding="utf-8")
        saved.append(str(target))
    return saved


class GWSweTaskConfig(TaskConfig):
    name: str = "gw_swe_task"
    workdir: str = "/workspace/repo"
    eval_timeout: float = Field(default=600.0, description="eval timeout (s) inside the sandbox")
    save_dsh_sessions: bool = Field(default=True, description="copy DSH session.jsonl out before teardown")
    dsh_sessions_dir: str | None = Field(default=None, description="destination dir for DSH session logs")
    base_commit: str | None = None
    test_patch: str | None = None
    test_cmd: str | None = None
    FAIL_TO_PASS: Any = None
    PASS_TO_PASS: Any = None
    reward_backend: str = Field(
        default="uni_agent",
        description="reward backend: 'uni_agent' (dispatch on reward_dataset; default), "
        "'swe_rebench' (uni-agent swe_rebench reward), 'terminal_bench' (uni-agent terminal_bench "
        "verifier), or 'legacy' (plugin's own gw_tasks eval)",
    )
    reward_dataset: str | None = Field(
        default=None,
        description="uni-agent task family used for reward (swe_rebench / terminal_bench / ...); "
        "defaults to metadata['dataset'] or auto-detected from the metadata shape",
    )
    skip_eval_if_unfinished: bool = Field(
        default=False, description="skip reward evaluation when the agent did not finish normally"
    )


def _install_session_proxy(task: Any, dest: Path) -> dict[str, Any]:
    """Wrap task.build_sandbox so DSH session logs are saved before teardown."""
    state: dict[str, Any] = {"proxy": None}
    orig_build = task.build_sandbox

    def _wrapped() -> Any:
        proxy = _DshSessionCollectingSandbox(orig_build(), dest)
        state["proxy"] = proxy
        return proxy

    task.build_sandbox = _wrapped
    return state


@register_task("gw_swe_task")
class GWSweTask(Task):
    name = "gw_swe_task"
    config_model = GWSweTaskConfig

    async def run(self) -> TaskResult:
        cfg: GWSweTaskConfig = self.config  # type: ignore[assignment]
        state: dict[str, Any] = {"proxy": None}
        if cfg.save_dsh_sessions and cfg.dsh_sessions_dir:
            state = _install_session_proxy(self, Path(cfg.dsh_sessions_dir))
        async with self.build_sandbox() as sandbox:
            await sandbox.exec(["mkdir", "-p", cfg.workdir])
            agent = self.build_agent()
            agent_result = await agent.run(sandbox=sandbox, messages=self.config.prompt, workdir=cfg.workdir)
            finished = bool(agent_result.finished)
        proxy = state.get("proxy")
        info: dict[str, Any] = {
            "workdir": cfg.workdir,
            "agent_info": _json_safe(agent_result.info),
            "finished": finished,
            "dsh_sessions": _json_safe(getattr(proxy, "files", []) if proxy else []),
            "dsh_sessions_copy_ms": getattr(proxy, "copy_ms", None) if proxy else None,
        }
        return TaskResult(
            reward=1.0 if finished else 0.0,
            accuracy=1.0 if finished else 0.0,
            finished=finished,
            extra_info=info,
        )


_START_MARK = "SWE_REWARD_START_7f3a"
_END_MARK = "SWE_REWARD_END_7f3a"
_ANSI_RE = __import__("re").compile(r"\x1b\[[0-9;]*m|\r")


def _parse_pytest_log(log: str) -> dict[str, str]:
    statuses = ("PASSED", "FAILED", "ERROR", "SKIPPED", "XFAIL", "XPASS")
    result: dict[str, str] = {}
    for line in log.split("\n"):
        line = line.strip()
        if not line:
            continue
        if any(line.startswith(s + " ") for s in statuses) and "::" in line:
            parts = line.split(None, 1)
            result[parts[1].split(" - ")[0].strip()] = parts[0]
        elif "::" in line:
            parts = line.split()
            # handle both "tests/x.py::t PASSED" and "tests/x.py::t PASSED [ 50%]"
            status_tok = next((tok for tok in parts[1:] if tok in statuses), None)
            if status_tok is not None:
                result[parts[0]] = status_tok
    return result


def _as_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return json.loads(value) if value.strip() else []
    return list(value)


def _evaluate_reward(meta: dict[str, Any], test_output: str) -> dict[str, Any]:
    fail_to_pass = _as_list(meta.get("FAIL_TO_PASS"))
    pass_to_pass = _as_list(meta.get("PASS_TO_PASS"))
    status = _parse_pytest_log(test_output)
    f2p_ok = all(status.get(t) in ("PASSED", "XFAIL") for t in fail_to_pass) if fail_to_pass else False
    p2p_ok = all(status.get(t) in ("PASSED", "XFAIL", "SKIPPED") for t in pass_to_pass) if pass_to_pass else True
    return {
        "resolved": bool(f2p_ok and p2p_ok),
        "found_eval_status": bool(status),
        "fail_to_pass_ok": f2p_ok,
        "pass_to_pass_ok": p2p_ok,
        "num_tests_parsed": len(status),
    }


def _eval_script(meta: dict[str, Any], workdir: str) -> str:
    test_patch = meta.get("test_patch") or ""
    base_commit = meta.get("base_commit") or ""
    test_files = []
    for line in test_patch.splitlines():
        if line.startswith("+++ b/"):
            p = line[6:].strip()
            if p and p not in test_files:
                test_files.append(p)
    reset_cmd = (
        f"git checkout {base_commit} {' '.join(test_files)}" if test_files and base_commit else "echo skip-reset"
    )
    test_cmd = meta.get("test_cmd") or "pytest -q"
    if isinstance(test_cmd, list):
        test_cmd = " ".join(test_cmd)
    if test_files:
        test_cmd = test_cmd + " " + " ".join(test_files)
    return "\n".join(
        [
            "#!/bin/bash",
            "set -uxo pipefail",
            f"cd {workdir}",
            f"git config --global --add safe.directory {workdir}",
            reset_cmd,
            f"cat > /tmp/test_patch.diff <<'EOF_PATCH_7f3a'\n{test_patch}\nEOF_PATCH_7f3a",
            "git apply -v /tmp/test_patch.diff || true",
            f"echo '{_START_MARK}'",
            test_cmd,
            f"echo '{_END_MARK}'",
            reset_cmd,
        ]
    )


async def _run_eval(meta: dict[str, Any], sandbox: Any, workdir: str, eval_timeout: float) -> dict[str, Any]:
    script = _eval_script(meta, workdir)
    await sandbox.write_file("/tmp/gw_eval_script.sh", script)
    t0 = time.perf_counter()
    resp = await sandbox.exec_shell("bash /tmp/gw_eval_script.sh 2>&1", timeout=eval_timeout)
    elapsed = round(time.perf_counter() - t0, 3)
    output = getattr(resp, "stdout", "") or ""
    output = _ANSI_RE.sub("", output)
    if _START_MARK in output and _END_MARK in output:
        test_text = output.split(_START_MARK, 1)[1].split(_END_MARK, 1)[0]
    else:
        test_text = output
    report = _evaluate_reward(meta, test_text)
    report["eval_completed"] = getattr(resp, "exit_code", 1) == 0
    report["eval_execution_time"] = elapsed
    return report


def _looks_like_swe_rebench(meta: dict[str, Any]) -> bool:
    return bool(
        meta.get("test_patch") and meta.get("base_commit") and (meta.get("FAIL_TO_PASS") or meta.get("PASS_TO_PASS"))
    )


def _looks_like_terminal_bench(meta: dict[str, Any]) -> bool:
    return bool(meta.get("tests_archive") and meta.get("verifier_timeout") is not None)


def resolve_reward_backend(cfg: GWSweTaskConfig) -> tuple[str, str | None]:
    """Resolve ``(backend, dataset_family)`` from the task config.

    ``reward_backend`` defaults to ``uni_agent``: the reward is computed by
    uni-agent's own task family.  The family comes from ``reward_dataset``,
    ``metadata['dataset']`` or is auto-detected from the metadata shape
    (swe-rebench metadata has test_patch/base_commit/FAIL_TO_PASS;
    terminal-bench metadata has tests_archive/verifier_timeout).  Explicit
    ``legacy`` keeps the plugin's own pytest-file eval.
    """
    backend = (cfg.reward_backend or "uni_agent").strip().lower()
    meta = cfg.metadata if isinstance(cfg.metadata, dict) else {}
    family = (cfg.reward_dataset or meta.get("dataset") or "").strip().lower() or None
    if backend in ("uni_agent", "uni-agent"):
        if family is None:
            if _looks_like_swe_rebench(meta):
                family = "swe_rebench"
            elif _looks_like_terminal_bench(meta):
                family = "terminal_bench"
        if family is None:
            raise ValueError(
                "reward_backend='uni_agent' needs metadata['dataset'] or reward_dataset "
                "(e.g. 'swe_rebench' or 'terminal_bench')"
            )
        return "uni_agent", family
    return backend, family


async def _prepare_swe_rebench_sandbox(meta: dict[str, Any], sandbox: Any, workdir: str) -> dict[str, Any]:
    """Adapt the swb template layout to what uni-agent swe_rebench reward expects.

    The swb-* templates put the repo at ``/workspace/<repo>`` while
    ``uni_agent.tasks.swe_rebench.reward`` hard-codes ``cd /testbed`` (and runs
    ``git checkout <base_commit> <files>`` there).  Symlink ``/testbed`` to the
    job workdir and fill the fields the reward needs (``log_parser`` defaults
    to ``parse_log_pytest``).
    """
    m = dict(meta)
    if not m.get("log_parser"):
        m["log_parser"] = "parse_log_pytest"
    if not m.get("instance_id") and m.get("repo"):
        m["instance_id"] = str(m.get("repo")).replace("/", "__")
    if workdir and workdir != "/testbed":
        res = await sandbox.exec_shell(f"ln -sfn {workdir} /testbed && test -d /testbed")
        if res.exit_code != 0:
            raise RuntimeError(f"failed to link /testbed -> {workdir}: {res.stderr.strip()}")
    return m


async def _run_uni_agent_reward(
    meta: dict[str, Any], sandbox: Any, workdir: str, eval_timeout: float, family: str
) -> dict[str, Any]:
    """Run uni-agent's own reward implementation for the given task family."""
    fam = (family or "").strip().lower()
    if fam in ("swe_rebench", "swe-rebench"):
        from uni_agent.tasks.swe_rebench.reward import compute_reward

        prepared = await _prepare_swe_rebench_sandbox(meta, sandbox, workdir)
        return await compute_reward(prepared, sandbox, eval_timeout)
    if fam in ("terminal_bench", "terminal-bench"):
        from uni_agent.tasks.terminal_bench.reward import compute_reward

        return await compute_reward(meta, sandbox)
    if fam == "swe_bench":
        from uni_agent.tasks.swe_bench.reward import compute_reward

        return await compute_reward(meta, sandbox, eval_timeout)
    if fam == "swe_bench_pro":
        from uni_agent.tasks.swe_bench_pro.reward import compute_reward

        return await compute_reward(meta, sandbox, eval_timeout)
    raise ValueError(f"unsupported reward_dataset {family!r}")


def _normalize_reward_result(family: str | None, result: dict[str, Any]) -> dict[str, Any]:
    """Normalise a uni-agent reward dict to our {resolved, eval_completed, eval_execution_time}."""
    out = dict(result or {})
    if "resolved" not in out:
        out["resolved"] = bool(out.get("reward") == 1.0)
    if "eval_execution_time" not in out and "time" in out:
        out["eval_execution_time"] = out["time"]
    if "eval_completed" not in out:
        out["eval_completed"] = bool(out.get("resolved") or out.get("eval_execution_time") is not None)
    out["reward_dataset"] = family
    return out


@register_task("gw_swe_eval_task")
class GWSweEvalTask(GWSweTask):
    """Run agent + SWE/Terminal-Bench evaluation, reward = resolved (fail_to_pass & pass_to_pass)."""

    name = "gw_swe_eval_task"
    config_model = GWSweTaskConfig

    async def run(self) -> TaskResult:
        cfg: GWSweTaskConfig = self.config  # type: ignore[assignment]
        state: dict[str, Any] = {"proxy": None}
        if cfg.save_dsh_sessions and cfg.dsh_sessions_dir:
            state = _install_session_proxy(self, Path(cfg.dsh_sessions_dir))
        meta = cfg.metadata if isinstance(cfg.metadata, dict) else {}
        backend: str | None = None
        family: str | None = None
        eval_info: dict[str, Any] = {}
        try:
            backend, family = resolve_reward_backend(cfg)
        except Exception as exc:
            eval_info = {
                "resolved": False,
                "eval_completed": False,
                "eval_error": f"{type(exc).__name__}: {exc}",
                "eval_execution_time": None,
            }
        async with self.build_sandbox() as sandbox:
            await sandbox.exec(["mkdir", "-p", cfg.workdir])
            agent = self.build_agent()
            agent_result = await agent.run(sandbox=sandbox, messages=self.config.prompt, workdir=cfg.workdir)
            finished = bool(agent_result.finished)
            if not eval_info and backend is not None and not (cfg.skip_eval_if_unfinished and not finished):
                try:
                    if backend == "legacy":
                        if meta.get("test_patch") and (meta.get("FAIL_TO_PASS") or meta.get("PASS_TO_PASS")):
                            eval_info = await _run_eval(meta, sandbox, cfg.workdir, cfg.eval_timeout)
                    else:
                        eval_info = _normalize_reward_result(
                            family,
                            await _run_uni_agent_reward(
                                meta, sandbox, cfg.workdir, cfg.eval_timeout, family or "swe_rebench"
                            ),
                        )
                except Exception as exc:
                    eval_info = {
                        "resolved": False,
                        "eval_completed": False,
                        "eval_error": f"{type(exc).__name__}: {exc}",
                        "eval_execution_time": None,
                    }
        proxy = state.get("proxy")
        resolved = bool(eval_info.get("resolved"))
        reward_val = eval_info.get("reward")
        if backend != "legacy" and isinstance(reward_val, (int, float)):
            reward_score = float(reward_val)
        else:
            reward_score = 1.0 if resolved else 0.0
        info: dict[str, Any] = {
            "workdir": cfg.workdir,
            "agent_info": _json_safe(agent_result.info),
            "finished": finished,
            "reward_backend": backend,
            "reward_dataset": family,
            "eval": _json_safe(eval_info),
            "resolved": resolved,
            "dsh_sessions": _json_safe(getattr(proxy, "files", []) if proxy else []),
            "dsh_sessions_copy_ms": getattr(proxy, "copy_ms", None) if proxy else None,
        }
        return TaskResult(
            reward=reward_score,
            accuracy=reward_score,
            finished=finished,
            extra_info=info,
        )
