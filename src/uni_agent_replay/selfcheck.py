"""Offline self-check: proves record/replay works without a real model.

Case 1 exercises the boundary server directly: an SSE response is recorded
through the boundary and replayed byte-for-byte after the upstream is gone,
and a request whose tool-result text differs still matches (the summarizer
ignores tool content).

Case 2 runs a real uni-agent task end to end: record a scripted ReAct episode
against a fake model, shut the model down, then replay the same task in a
fresh sandbox and require identical outcomes with full exchange consumption.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import aiohttp

from . import __version__
from .fake_upstream import FakeUpstream, chat_response, sse_body, tool_call
from .models import Manifest, RunMeta, now_iso
from .runner import RunSpec, record_runs, replay_runs, uni_agent_commit
from .server import RecordBoundary, ReplayBoundary
from .store import Recording, RecordingWriter


def _report(name: str, passed: bool) -> None:
    print(f"   [{'PASS' if passed else 'FAIL'}] {name}")


def _manifest(recording_id: str) -> Manifest:
    return Manifest.new(recording_id, uni_agent_commit=uni_agent_commit(), plugin_version=__version__)


def _command_ok(command: list[str]) -> bool:
    try:
        proc = subprocess.run(command, capture_output=True, timeout=30)
        return proc.returncode == 0
    except Exception:
        return False


def _sandbox_config(sandbox: str, image: str) -> dict[str, Any] | None:
    if sandbox == "local":
        return {"provider": "local"}
    docker_ok = _command_ok(["docker", "info"]) and _command_ok(["docker", "image", "inspect", image])
    if sandbox == "docker":
        if not docker_ok:
            print(f"   docker or image {image!r} is not available", file=sys.stderr)
            return None
        return {"provider": "docker", "image": image}
    if docker_ok:
        return {"provider": "docker", "image": image}
    print("   docker unavailable; falling back to the local sandbox provider")
    return {"provider": "local"}


async def run(
    *,
    sandbox: str = "auto",
    image: str = "python:3.12",
    work_dir: Path | None = None,
    keep: bool = False,
) -> int:
    from . import smoke  # noqa: F401 — registers the "replay_smoke" task

    work = Path(work_dir) if work_dir is not None else Path(tempfile.mkdtemp(prefix="uni-agent-replay-selfcheck-"))
    work.mkdir(parents=True, exist_ok=True)
    print(f"self-check work dir: {work}")
    failures: list[str] = []
    try:
        if not await _case_streaming_roundtrip(work / "case1"):
            failures.append("case 1 (streaming round-trip)")
        if not await _case_agent_record_replay(work / "case2", sandbox=sandbox, image=image):
            failures.append("case 2 (agent record/replay)")
    finally:
        if keep:
            print(f"keeping work dir: {work}")
        else:
            shutil.rmtree(work, ignore_errors=True)
    if failures:
        print("SELF-CHECK FAILED: " + "; ".join(failures), file=sys.stderr)
        return 1
    print("SELF-CHECK PASSED")
    return 0


async def _case_streaming_roundtrip(work: Path) -> bool:
    print("== case 1: boundary server streaming round-trip ==")
    work.mkdir(parents=True, exist_ok=True)
    ok = True
    root = work / "recordings"
    recording_id = "selfcheck-stream"
    run_id = "stream-run"
    writer = RecordingWriter(root, recording_id, _manifest(recording_id))
    writer.begin_run(RunMeta(run_id=run_id, created_at=now_iso(), task_config={}, model_name="smoke-model"))

    stream_request = {"model": "smoke-model", "stream": True, "messages": [{"role": "user", "content": "hi"}]}
    plain_request = {
        "model": "smoke-model",
        "messages": [
            {"role": "user", "content": "hi"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [tool_call("call_1", "shell", {"command": "echo hi"})],
            },
            {"role": "tool", "tool_call_id": "call_1", "name": "shell", "content": "observed-on-record"},
        ],
    }

    fake = FakeUpstream(
        [
            {"kind": "sse", "body": sse_body(["Hello", ", ", "streaming", " world"])},
            {"kind": "json", "body": chat_response(content="plain reply")},
        ]
    )
    fake_base = await fake.start()
    boundary = RecordBoundary(writer, f"{fake_base}/v1")
    base = await boundary.start()
    try:
        async with aiohttp.ClientSession() as client:
            async with client.post(f"{base}/rec/{run_id}/v1/chat/completions", json=stream_request) as resp:
                recorded_stream = await resp.read()
                recorded_stream_status = resp.status
                recorded_stream_ct = resp.headers.get("Content-Type")
            async with client.post(f"{base}/rec/{run_id}/v1/chat/completions", json=plain_request) as resp:
                recorded_plain = await resp.read()
                recorded_plain_status = resp.status
    finally:
        await boundary.stop()
        await fake.stop()

    writer.finalize({})
    recording = Recording.load(root, recording_id)
    replay = ReplayBoundary(recording, run_map={run_id: run_id})
    replay_base = await replay.start()
    try:
        async with aiohttp.ClientSession() as client:
            async with client.post(
                f"{replay_base}/rep/{recording_id}/{run_id}/v1/chat/completions", json=stream_request
            ) as resp:
                replayed_stream = await resp.read()
                replayed_stream_status = resp.status
                replayed_stream_ct = resp.headers.get("Content-Type")
            mutated = {
                **plain_request,
                "messages": [
                    *plain_request["messages"][:-1],
                    {**plain_request["messages"][-1], "content": "observed-on-replay"},
                ],
            }
            async with client.post(
                f"{replay_base}/rep/{recording_id}/{run_id}/v1/chat/completions", json=mutated
            ) as resp:
                replayed_plain = await resp.read()
                replayed_plain_status = resp.status
    finally:
        await replay.stop()

    stats = replay.stats()[run_id]
    checks = [
        ("stream response bytes identical", replayed_stream == recorded_stream),
        ("stream status identical", replayed_stream_status == recorded_stream_status),
        ("stream content-type identical", replayed_stream_ct == recorded_stream_ct),
        ("plain response bytes identical", replayed_plain == recorded_plain),
        ("plain status identical", replayed_plain_status == recorded_plain_status),
        ("all recorded exchanges consumed", stats["remaining"] == 0),
        ("no replay misses", stats["misses"] == 0),
    ]
    for name, passed in checks:
        _report(name, passed)
        ok = ok and passed
    print(
        f"   exchanges: {stats['matched']}/{stats['total']} consumed, "
        f"{len(recorded_stream)} streamed bytes, {len(recorded_plain)} plain bytes"
    )
    return ok


async def _case_agent_record_replay(work: Path, *, sandbox: str, image: str) -> bool:
    print("== case 2: uni-agent task record -> replay (no model on replay) ==")
    work.mkdir(parents=True, exist_ok=True)
    sandbox_cfg = _sandbox_config(sandbox, image)
    if sandbox_cfg is None:
        return False
    provider = sandbox_cfg["provider"]
    print(f"   sandbox provider: {provider}" + (f" (image {sandbox_cfg['image']})" if provider == "docker" else ""))

    task_config: dict[str, Any] = {
        "name": "replay_smoke",
        "sandbox": sandbox_cfg,
        "agent": {
            "name": "react",
            "max_steps": 8,
            "tools": [{"name": "str_replace_editor"}, {"name": "submit"}],
        },
        "prompt": [
            {
                "role": "user",
                "content": (
                    "Create the file hello.txt in the working directory with exactly the content "
                    "'replay-smoke-ok' (no trailing newline), view it to verify, then finish."
                ),
            }
        ],
        "workdir": "/tmp/replay-smoke",
        "file_name": "hello.txt",
        "expected_content": "replay-smoke-ok",
    }
    turns = [
        {
            "kind": "json",
            "body": chat_response(
                tool_calls=[
                    tool_call(
                        "call-1",
                        "str_replace_editor",
                        {"command": "create", "path": "/tmp/replay-smoke/hello.txt", "file_text": "replay-smoke-ok"},
                    )
                ]
            ),
        },
        {
            "kind": "json",
            "body": chat_response(
                tool_calls=[
                    tool_call(
                        "call-2", "str_replace_editor", {"command": "view", "path": "/tmp/replay-smoke/hello.txt"}
                    )
                ]
            ),
        },
        {"kind": "json", "body": chat_response(content="Created and verified hello.txt.")},
    ]

    root = work / "recordings"
    recording_id = "selfcheck-agent"
    writer = RecordingWriter(root, recording_id, _manifest(recording_id))
    fake = FakeUpstream(turns)
    fake_base = await fake.start()
    spec = RunSpec(run_id="smoke-0001", task_config=task_config, model_name="smoke-model", timeout_s=600)
    try:
        outcomes = await record_runs(
            [spec], writer=writer, upstream_base=f"{fake_base}/v1", log_root=work / "record-logs"
        )
    finally:
        await fake.stop()
    recorded = outcomes[0]
    writer.finalize({recorded.run_id: recorded})
    print(
        f"   recorded: reward={recorded.reward} finished={recorded.finished} "
        f"exchanges={recorded.exchange_count} error={recorded.error}"
    )
    ok = True
    for name, passed in (
        ("recorded run succeeded", recorded.error is None),
        ("recorded reward is 1.0", recorded.reward == 1.0),
        ("recorded 3 model exchanges", recorded.exchange_count == 3),
    ):
        _report(name, passed)
        ok = ok and passed
    if not ok:
        return False

    recording = Recording.load(root, recording_id)
    outcomes, _ = await replay_runs(recording, log_root=work / "replay-logs", timeout_s=600)
    replayed = outcomes[0]
    stats = replayed.boundary_stats or {}
    print(
        f"   replayed: reward={replayed.reward} finished={replayed.finished} "
        f"matched={stats.get('matched')}/{stats.get('total')} error={replayed.error}"
    )
    recorded_content = (recorded.extra_info or {}).get("file_content")
    replayed_content = (replayed.extra_info or {}).get("file_content")
    for name, passed in (
        ("replayed run succeeded", replayed.error is None),
        ("replay reward matches the recording", replayed.reward == recorded.reward),
        ("replay finished flag matches", replayed.finished == recorded.finished),
        ("sandbox file content matches", recorded_content == replayed_content),
        ("all recorded exchanges consumed", stats.get("remaining") == 0),
        ("no replay misses", stats.get("misses") == 0),
    ):
        _report(name, passed)
        ok = ok and passed
    return ok
