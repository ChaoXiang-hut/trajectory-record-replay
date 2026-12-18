"""Boundary server round-trips over real HTTP (pure layer, no uni-agent).

This is the pytest port of selfcheck case 1 plus the P0-3/P0-4 regression
cases, so the record/replay core is exercised in CI.
"""

from __future__ import annotations

import asyncio

import aiohttp
import pytest

from uni_agent_replay.fake_upstream import FakeUpstream, chat_response, sse_body, tool_call
from uni_agent_replay.models import Manifest, RunMeta, now_iso
from uni_agent_replay.server import RecordBoundary, ReplayBoundary
from uni_agent_replay.store import Recording, RecordingWriter


def _writer(root, recording_id: str) -> RecordingWriter:
    return RecordingWriter(
        root, recording_id, Manifest.new(recording_id, uni_agent_commit=None, plugin_version="test")
    )


def _begin(writer: RecordingWriter, run_id: str = "r1") -> None:
    writer.begin_run(RunMeta(run_id=run_id, created_at=now_iso(), task_config={}, model_name="smoke-model"))


STREAM_REQUEST = {"model": "smoke-model", "stream": True, "messages": [{"role": "user", "content": "hi"}]}

PLAIN_REQUEST = {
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


def test_roundtrip_replays_bytes_and_tolerates_tool_output_changes(tmp_path):
    async def record():
        writer = _writer(tmp_path, "rec-rt")
        _begin(writer)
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
                async with client.post(f"{base}/rec/r1/v1/chat/completions", json=STREAM_REQUEST) as resp:
                    stream_body = await resp.read()
                    stream_ct = resp.headers.get("Content-Type")
                    stream_status = resp.status
                async with client.post(f"{base}/rec/r1/v1/chat/completions", json=PLAIN_REQUEST) as resp:
                    plain_body = await resp.read()
                    plain_status = resp.status
        finally:
            await boundary.stop()
            await fake.stop()
        return writer, (stream_body, stream_ct, stream_status), (plain_body, plain_status)

    writer, stream, plain = asyncio.run(record())
    writer.finalize({})
    recording = Recording.load(tmp_path, "rec-rt")

    async def replay():
        boundary = ReplayBoundary(recording, run_map={"r1": "r1"})
        base = await boundary.start()
        mutated = {
            **PLAIN_REQUEST,
            "messages": [
                *PLAIN_REQUEST["messages"][:-1],
                {**PLAIN_REQUEST["messages"][-1], "content": "observed-on-replay"},
            ],
        }
        try:
            async with aiohttp.ClientSession() as client:
                async with client.post(f"{base}/rep/rec-rt/r1/v1/chat/completions", json=STREAM_REQUEST) as resp:
                    stream_body = await resp.read()
                    stream_ct = resp.headers.get("Content-Type")
                    stream_status = resp.status
                async with client.post(f"{base}/rep/rec-rt/r1/v1/chat/completions", json=mutated) as resp:
                    plain_body = await resp.read()
                    plain_status = resp.status
            stats = boundary.stats()["r1"]
        finally:
            await boundary.stop()
        return (stream_body, stream_ct, stream_status), (plain_body, plain_status), stats

    got_stream, got_plain, stats = asyncio.run(replay())
    assert got_stream == stream
    assert got_plain == plain
    assert stats["remaining"] == 0
    assert stats["misses"] == 0


def test_sse_without_done_is_recorded_incomplete(tmp_path):
    truncated = b'data: {"choices": []}\n\n'  # a valid event, but no terminal [DONE]

    async def scenario():
        writer = _writer(tmp_path, "rec-sse")
        _begin(writer)
        fake = FakeUpstream([{"kind": "sse", "body": truncated}])
        fake_base = await fake.start()
        boundary = RecordBoundary(writer, f"{fake_base}/v1")
        base = await boundary.start()
        try:
            async with aiohttp.ClientSession() as client:
                async with client.post(f"{base}/rec/r1/v1/chat/completions", json=STREAM_REQUEST) as resp:
                    body = await resp.read()
        finally:
            # stop() waits for in-flight handlers, so the post-response
            # bookkeeping (promote/commit/stats) is guaranteed to be done.
            await boundary.stop()
            await fake.stop()
        return writer, body, boundary.stats()["r1"]

    writer, body, stats = asyncio.run(scenario())
    assert body == truncated  # the agent still receives the full stream
    assert stats["incomplete"] == 1
    writer.finalize({})
    with pytest.raises(ValueError, match="not complete"):
        Recording.load(tmp_path, "rec-sse")


def test_replay_miss_returns_409_and_unknown_run_404(tmp_path):
    async def record():
        writer = _writer(tmp_path, "rec-miss")
        _begin(writer)
        fake = FakeUpstream([{"kind": "json", "body": chat_response(content="plain")}])
        fake_base = await fake.start()
        boundary = RecordBoundary(writer, f"{fake_base}/v1")
        base = await boundary.start()
        try:
            async with aiohttp.ClientSession() as client:
                async with client.post(
                    f"{base}/rec/r1/v1/chat/completions", json=PLAIN_REQUEST
                ) as resp:
                    await resp.read()
        finally:
            await boundary.stop()
            await fake.stop()
        return writer

    writer = asyncio.run(record())
    writer.finalize({})
    recording = Recording.load(tmp_path, "rec-miss")

    async def replay():
        boundary = ReplayBoundary(recording, run_map={"r1": "r1"})
        base = await boundary.start()
        try:
            async with aiohttp.ClientSession() as client:
                async with client.post(
                    f"{base}/rep/rec-miss/r1/v1/chat/completions", json=STREAM_REQUEST
                ) as resp:
                    miss_status = resp.status
                    miss_body = await resp.json()
                async with client.post(
                    f"{base}/rep/rec-miss/other/v1/chat/completions", json=PLAIN_REQUEST
                ) as resp:
                    unknown_status = resp.status
            stats = boundary.stats()
        finally:
            await boundary.stop()
        return miss_status, miss_body, unknown_status, stats

    miss_status, miss_body, unknown_status, stats = asyncio.run(replay())
    assert miss_status == 409
    assert miss_body["error"]["type"] == "replay_miss"
    assert unknown_status == 404
    assert stats["r1"]["misses"] == 1
    assert stats["r1"]["remaining"] == 1


def test_error_responses_are_counted_and_replayed(tmp_path):
    """A fully transferred error response is valid evidence: counted, replayable."""
    error_body = {"error": {"message": "model overloaded"}}

    async def record():
        writer = _writer(tmp_path, "rec-err")
        _begin(writer)
        fake = FakeUpstream([{"kind": "json", "status": 503, "body": error_body}])
        fake_base = await fake.start()
        boundary = RecordBoundary(writer, f"{fake_base}/v1")
        base = await boundary.start()
        try:
            async with aiohttp.ClientSession() as client:
                async with client.post(f"{base}/rec/r1/v1/chat/completions", json=STREAM_REQUEST) as resp:
                    body = await resp.read()
                    status = resp.status
        finally:
            await boundary.stop()
            await fake.stop()
        return writer, body, status, boundary.stats()["r1"]

    writer, body, status, stats = asyncio.run(record())
    assert status == 503
    assert stats == {"exchanges": 1, "incomplete": 0, "error_responses": 1}
    writer.finalize({})
    recording = Recording.load(tmp_path, "rec-err")  # complete: the failure was fully recorded

    async def replay():
        boundary = ReplayBoundary(recording, run_map={"r1": "r1"})
        base = await boundary.start()
        try:
            async with aiohttp.ClientSession() as client:
                async with client.post(
                    f"{base}/rep/rec-err/r1/v1/chat/completions", json=STREAM_REQUEST
                ) as resp:
                    body = await resp.read()
                    status = resp.status
        finally:
            await boundary.stop()
        return body, status

    replayed_body, replayed_status = asyncio.run(replay())
    assert replayed_status == 503
    assert replayed_body == body
