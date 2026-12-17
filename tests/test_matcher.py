"""Tests for the per-run replay matcher (pure, no uni-agent needed)."""

from __future__ import annotations

import pytest

from uni_agent_replay.matcher import ReplayMiss, ReplayRunState
from uni_agent_replay.models import ExchangeRecord
from uni_agent_replay.protocols import summarize_request


def _record(index: int, digest: str, kind: str = "openai-chat-v1") -> ExchangeRecord:
    return ExchangeRecord(
        index=index,
        method="POST",
        path="/chat/completions",
        summary_kind=kind,
        summary=digest,
        request_bytes=1,
        request_sha256="0" * 64,
        request_content_type="application/json",
        response_status=200,
        response_bytes=1,
        response_sha256="0" * 64,
        response_content_type="application/json",
        response_content_encoding=None,
        started_at=0.0,
        request_done_at=0.0,
        upstream_started_at=0.0,
        upstream_done_at=0.0,
        complete=True,
    )


def _summary(body: bytes, path: str = "/chat/completions") -> object:
    return summarize_request("POST", path, body, "application/json")


def test_unique_candidates_are_consumed_once() -> None:
    first = _summary(b'{"model":"m","messages":[{"role":"user","content":"a"}]}')
    second = _summary(b'{"model":"m","messages":[{"role":"user","content":"b"}]}')
    state = ReplayRunState("run", [_record(0, first.digest), _record(1, second.digest)])

    assert state.match(first).index == 0
    assert state.match(second).index == 1
    assert state.consumed_count == 2
    with pytest.raises(ReplayMiss):
        state.match(first)


def test_duplicates_consume_in_recorded_order() -> None:
    summary = _summary(b'{"model":"m","messages":[{"role":"user","content":"a"}]}')
    state = ReplayRunState("run", [_record(0, summary.digest), _record(1, summary.digest)])

    assert state.match(summary).index == 0
    assert state.match(summary).index == 1
    with pytest.raises(ReplayMiss):
        state.match(summary)


def test_unknown_digest_fails_closed() -> None:
    known = _summary(b'{"model":"m","messages":[{"role":"user","content":"a"}]}')
    unknown = _summary(b'{"model":"m","messages":[{"role":"user","content":"zzz"}]}')
    state = ReplayRunState("run", [_record(0, known.digest)])
    with pytest.raises(ReplayMiss):
        state.match(unknown)


def test_kind_mismatch_fails_closed() -> None:
    summary = _summary(b'{"model":"m","messages":[{"role":"user","content":"a"}]}')
    state = ReplayRunState("run", [_record(0, summary.digest, kind="opaque-v1")])
    with pytest.raises(ReplayMiss):
        state.match(summary)


def test_reordering_is_tolerated() -> None:
    first = _summary(b'{"model":"m","messages":[{"role":"user","content":"a"}]}')
    second = _summary(b'{"model":"m","messages":[{"role":"user","content":"b"}]}')
    state = ReplayRunState("run", [_record(0, first.digest), _record(1, second.digest)])

    # A concurrent agent may interleave differently than the recorded order.
    assert state.match(second).index == 1
    assert state.match(first).index == 0
    assert state.remaining_count == 0
