"""Boundary authentication and exposure guards."""

from __future__ import annotations

import asyncio

import aiohttp
import pytest

from uni_agent_replay.fake_upstream import FakeUpstream, chat_response
from uni_agent_replay.models import Manifest, RunMeta, now_iso
from uni_agent_replay.server import RecordBoundary
from uni_agent_replay.store import RecordingWriter


def _boundary(tmp_path, **kwargs):
    writer = RecordingWriter(
        tmp_path, "rec-auth", Manifest.new("rec-auth", uni_agent_commit=None, plugin_version="test")
    )
    writer.begin_run(RunMeta(run_id="r1", created_at=now_iso(), task_config={}))
    fake = FakeUpstream([{"kind": "json", "body": chat_response("ok")}])
    return writer, fake, RecordBoundary(writer, "http://127.0.0.1:1/v1", **kwargs)


def test_boundary_requires_token_on_non_loopback(tmp_path):
    _, _, boundary = _boundary(tmp_path)
    with pytest.raises(ValueError, match="refusing to serve"):
        asyncio.run(boundary.start("0.0.0.0", 0))


def test_token_gates_requests_and_stats(tmp_path):
    writer, fake, boundary = _boundary(tmp_path, boundary_token="secret")

    async def scenario():
        fake_base = await fake.start()
        boundary._upstream_base = f"{fake_base}/v1"
        base = await boundary.start()
        try:
            payload = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
            async with aiohttp.ClientSession() as client:
                async with client.post(f"{base}/rec/r1/v1/chat/completions", json=payload) as resp:
                    denied_status = resp.status
                async with client.post(
                    f"{base}/rec/r1/v1/chat/completions", json=payload, headers={"Authorization": "Bearer secret"}
                ) as resp:
                    allowed_status = resp.status
                async with client.get(f"{base}/stats") as resp:
                    stats_status = resp.status
        finally:
            await boundary.stop()
            await fake.stop()
        return denied_status, allowed_status, stats_status

    denied, allowed, stats = asyncio.run(scenario())
    assert denied == 401
    assert allowed == 200
    assert stats == 401
