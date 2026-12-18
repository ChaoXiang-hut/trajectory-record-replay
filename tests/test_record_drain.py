"""The record-side stats race: handler bookkeeping vs. agent finish.

An agent finishes as soon as it reads its last response, while the boundary
handler is still persisting that exchange (promote/fsync/JSONL/_note). Stats
may therefore only be read after the boundary has drained, or the last
exchange is undercounted. This test makes the race deterministic by slowing
the persistence down and using a task that returns the agent result with no
verification, so nothing masks the gap.
"""

from __future__ import annotations

import asyncio

import pytest

pytest.importorskip("uni_agent", reason="needs a uni-agent checkout on the path")

from uni_agent.tasks import Task, TaskConfig, TaskResult  # noqa: E402
from uni_agent.tasks.registry import register_task  # noqa: E402

from uni_agent_replay.fake_upstream import FakeUpstream, chat_response  # noqa: E402
from uni_agent_replay.models import Manifest  # noqa: E402
from uni_agent_replay.runner import RunSpec, record_runs  # noqa: E402
from uni_agent_replay.store import RecordingWriter, RunWriter  # noqa: E402


class FastFinishTaskConfig(TaskConfig):
    name: str = "fast_finish"


@register_task("fast_finish")
class FastFinishTask(Task):
    """One model call, then return the agent result with no verification."""

    name = "fast_finish"
    config_model = FastFinishTaskConfig

    async def run(self) -> TaskResult:
        async with self.build_sandbox() as sandbox:
            agent = self.build_agent()
            result = await agent.run(sandbox=sandbox, messages=self.config.prompt)
            return TaskResult(reward=1.0, finished=result.finished)


TASK = {
    "name": "fast_finish",
    "sandbox": {"provider": "local"},
    "agent": {"name": "react", "max_steps": 4, "tools": [{"name": "submit"}]},
    "prompt": [{"role": "user", "content": "say done"}],
}


def test_record_stats_are_final_after_drain(tmp_path, monkeypatch):
    original = RunWriter.commit_exchange

    async def slow_commit(self, record, request_body, chunks=None):
        await asyncio.sleep(0.05)  # deterministic: the handler lags the agent
        await original(self, record, request_body, chunks)

    monkeypatch.setattr(RunWriter, "commit_exchange", slow_commit)

    writer = RecordingWriter(
        tmp_path, "rec-drain", Manifest.new("rec-drain", uni_agent_commit=None, plugin_version="test")
    )
    fake = FakeUpstream([{"kind": "json", "body": chat_response("done")}])

    async def scenario():
        fake_base = await fake.start()
        try:
            return await record_runs(
                [RunSpec(run_id="r1", task_config=TASK, model_name="m", timeout_s=60)],
                writer=writer,
                upstream_base=f"{fake_base}/v1",
            )
        finally:
            await fake.stop()

    outcomes = asyncio.run(scenario())
    outcome = outcomes[0]
    assert outcome.error is None, outcome.error
    assert outcome.exchange_count == 1  # the race read 0: the agent finished first
    assert (outcome.boundary_stats or {}).get("exchanges") == 1
    writer.finalize({outcome.run_id: outcome})
