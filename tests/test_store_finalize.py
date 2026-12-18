"""Fail-closed finalize invariants (P0-1 regression tests).

A lost or half-persisted exchange must never yield a replayable recording,
no matter which code path dropped it.
"""

from __future__ import annotations

import asyncio

import pytest

from uni_agent_replay.canonical import sha256_bytes
from uni_agent_replay.models import ExchangeRecord, Manifest, RunMeta, now_iso
from uni_agent_replay.store import Recording, RecordingWriter

REQ = b"request"
RESP = b"response"


def _manifest(recording_id: str) -> Manifest:
    return Manifest.new(recording_id, uni_agent_commit=None, plugin_version="test")


def _meta(run_id: str) -> RunMeta:
    return RunMeta(run_id=run_id, created_at=now_iso(), task_config={})


def _exchange(index: int, *, complete: bool = True) -> ExchangeRecord:
    return ExchangeRecord(
        index=index,
        method="POST",
        path="/chat/completions",
        summary_kind="opaque-v1",
        summary=f"digest-{index}",
        request_bytes=len(REQ),
        request_sha256=sha256_bytes(REQ),
        request_content_type="application/json",
        response_status=200,
        response_bytes=len(RESP),
        response_sha256=sha256_bytes(RESP),
        response_content_type="application/json",
        response_content_encoding=None,
        started_at=0.0,
        request_done_at=0.0,
        upstream_started_at=None,
        upstream_done_at=None,
        complete=complete,
    )


async def _commit(run_writer, *, complete: bool = True) -> None:
    """Mirror the real flow: assign the arrival index, then persist."""
    index = await run_writer.next_index()
    run_writer.blobs_dir.joinpath(f"resp-{index:06d}.bin").write_bytes(RESP)  # promote() normally does this
    await run_writer.commit_exchange(_exchange(index, complete=complete), REQ)


def test_index_hole_marks_recording_incomplete(tmp_path):
    """An assigned-but-uncommitted exchange (crash/cancellation) fails closed."""
    writer = RecordingWriter(tmp_path, "rec-hole", _manifest("rec-hole"))
    run = writer.begin_run(_meta("run-1"))
    asyncio.run(_commit(run))
    asyncio.run(run.next_index())  # arrival index assigned, exchange never committed
    writer.finalize({})
    with pytest.raises(ValueError, match="not complete"):
        Recording.load(tmp_path, "rec-hole")


def test_poisoned_run_marks_recording_incomplete(tmp_path):
    """A persistence failure (disk error) fails closed even with a clean index."""
    writer = RecordingWriter(tmp_path, "rec-poison", _manifest("rec-poison"))
    run = writer.begin_run(_meta("run-1"))
    asyncio.run(_commit(run))
    run.mark_poisoned("disk full during commit")
    writer.finalize({})
    with pytest.raises(ValueError, match="not complete"):
        Recording.load(tmp_path, "rec-poison")


def test_incomplete_exchange_marks_recording_incomplete(tmp_path):
    """A committed-but-failed exchange (upstream error) also fails closed."""
    writer = RecordingWriter(tmp_path, "rec-incomplete", _manifest("rec-incomplete"))
    run = writer.begin_run(_meta("run-1"))
    asyncio.run(_commit(run, complete=False))
    writer.finalize({})
    with pytest.raises(ValueError, match="not complete"):
        Recording.load(tmp_path, "rec-incomplete")


def test_clean_recording_loads(tmp_path):
    writer = RecordingWriter(tmp_path, "rec-clean", _manifest("rec-clean"))
    run = writer.begin_run(_meta("run-1"))
    asyncio.run(_commit(run))
    asyncio.run(_commit(run))
    writer.finalize({})
    recording = Recording.load(tmp_path, "rec-clean")
    assert recording.run_ids() == ["run-1"]
    assert len(recording.exchanges("run-1")) == 2
