"""P2 features: aggregation, duplicate digests, verify, pacing."""

from __future__ import annotations

import asyncio

import aiohttp

from uni_agent_replay.cli import _percentile, _verify_against_recording
from uni_agent_replay.fake_upstream import FakeUpstream, chat_response
from uni_agent_replay.models import Manifest, RunMeta, RunOutcome, now_iso
from uni_agent_replay.server import RecordBoundary, ReplayBoundary
from uni_agent_replay.store import Recording, RecordingWriter


def test_percentile_edges() -> None:
    assert _percentile([], 0.5) == 0.0
    assert _percentile([1.0], 0.95) == 1.0
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert _percentile(values, 0.50) == 3.0  # nearest-rank median of 5 values
    assert _percentile(values, 0.99) == 5.0
    assert _percentile([1.0, 2.0, 3.0, 4.0], 0.99) == 4.0


def _record_one(writer: RecordingWriter, fake: FakeUpstream, payload: dict, *, begin: bool = False) -> None:
    async def run():
        if begin:
            writer.begin_run(RunMeta(run_id="r1", created_at=now_iso(), task_config={}))
        fake_base = await fake.start()
        boundary = RecordBoundary(writer, f"{fake_base}/v1")
        base = await boundary.start()
        try:
            async with aiohttp.ClientSession() as client:
                async with client.post(f"{base}/rec/r1/v1/chat/completions", json=payload) as resp:
                    await resp.read()
        finally:
            await boundary.stop()
            await fake.stop()

    asyncio.run(run())


def test_duplicate_digests_pacing_and_verify(tmp_path):
    payload = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}
    writer = RecordingWriter(tmp_path, "rec-p2", Manifest.new("rec-p2", uni_agent_commit=None, plugin_version="t"))
    _record_one(writer, FakeUpstream([{"kind": "json", "body": chat_response("a")}]), payload, begin=True)
    _record_one(writer, FakeUpstream([{"kind": "json", "body": chat_response("b")}]), payload)  # same shape: retry
    writer.run("r1").write_outcome(RunOutcome(run_id="r1", reward=1.0, finished=True, extra_info={"k": "v"}))
    writer.finalize({})
    assert writer.run("r1").duplicate_digests()  # the retried shape repeats

    recording = Recording.load(tmp_path, "rec-p2")

    async def paced():
        boundary = ReplayBoundary(recording, run_map={"r1": "r1"})
        boundary.enable_pacing(max_delay_s=0.05)
        base = await boundary.start()
        try:
            async with aiohttp.ClientSession() as client:
                async with client.post(f"{base}/rep/rec-p2/r1/v1/chat/completions", json=payload) as resp:
                    return resp.status, await resp.read()
        finally:
            await boundary.stop()

    status, _ = asyncio.run(paced())
    assert status == 200  # pacing still serves the recorded bytes

    recorded = recording.outcome("r1")
    assert recorded is not None
    good = {
        "recording_id": "rec-p2",
        "run_map": {"r1": "r1"},
        "runs": [
            {
                "run_id": "r1",
                "reward": recorded.reward,
                "finished": recorded.finished,
                "extra_info": recorded.extra_info,
            }
        ],
    }
    assert _verify_against_recording(recording, good) == {"r1": []}
    bad = {"recording_id": "rec-p2", "run_map": {"r1": "r1"}, "runs": [{"run_id": "r1", "reward": 0.0}]}
    diffs = _verify_against_recording(recording, bad)["r1"]
    assert any("reward" in d for d in diffs)
