"""Transparent-proxy header forwarding (P1-1)."""

from __future__ import annotations

import asyncio

import aiohttp

from uni_agent_replay.fake_upstream import FakeUpstream
from uni_agent_replay.models import Manifest, RunMeta, now_iso
from uni_agent_replay.server import (
    _REQUEST_HEADER_DROP,
    _RESPONSE_HEADER_DROP,
    RecordBoundary,
    _filter_headers,
)
from uni_agent_replay.store import RecordingWriter


def test_request_filter_drops_hop_by_hop_and_credentials() -> None:
    headers = {
        "Host": "boundary",
        "Content-Type": "application/json",
        "Content-Length": "3",
        "Authorization": "Bearer secret",
        "Cookie": "session=x",
        "Connection": "keep-alive",
        "X-Custom": "keep-me",
    }
    filtered = _filter_headers(headers, _REQUEST_HEADER_DROP)
    assert filtered == {"Content-Type": "application/json", "X-Custom": "keep-me"}


def test_response_filter_keeps_diagnostics_and_drops_framing() -> None:
    headers = {
        "Content-Type": "application/json",
        "Retry-After": "5",
        "X-Request-Id": "abc",
        "Transfer-Encoding": "chunked",
        "Content-Length": "10",
    }
    filtered = _filter_headers(headers, _RESPONSE_HEADER_DROP)
    assert filtered == {"Content-Type": "application/json", "Retry-After": "5", "X-Request-Id": "abc"}


def test_boundary_forwards_headers_both_ways(tmp_path):
    """Through the proxy: custom request headers arrive, auth is injected,
    cookies are dropped, and diagnostic response headers pass through."""

    async def scenario():
        writer = RecordingWriter(
            tmp_path, "rec-hdr", Manifest.new("rec-hdr", uni_agent_commit=None, plugin_version="test")
        )
        writer.begin_run(RunMeta(run_id="r1", created_at=now_iso(), task_config={}))
        fake = FakeUpstream([{"kind": "echo", "headers": {"X-Request-Id": "abc"}}])
        fake_base = await fake.start()
        boundary = RecordBoundary(writer, f"{fake_base}/v1", auth_token="upstream-secret")
        base = await boundary.start()
        try:
            async with aiohttp.ClientSession() as client:
                async with client.post(
                    f"{base}/rec/r1/v1/chat/completions",
                    json={"model": "m", "messages": [{"role": "user", "content": "hi"}]},
                    headers={"X-Custom": "keep-me", "Cookie": "session=x"},
                ) as resp:
                    body = await resp.json()
                    response_id_header = resp.headers.get("X-Request-Id")
        finally:
            await boundary.stop()
            await fake.stop()
        return body, response_id_header

    body, response_id_header = asyncio.run(scenario())
    echoed = body["headers"]
    assert echoed["X-Custom"] == "keep-me"  # custom headers are forwarded
    assert echoed["Authorization"] == "Bearer upstream-secret"  # injected, not passed through
    assert "Cookie" not in echoed  # credentials never forwarded
    # (The boundary's own client adds a fresh Host/User-Agent upstream; the
    # agent-supplied ones are dropped — covered by the pure filter test.)
    assert response_id_header == "abc"  # diagnostic response headers pass through
