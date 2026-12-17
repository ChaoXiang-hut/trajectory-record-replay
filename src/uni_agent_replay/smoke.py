"""A tiny uni-agent task used to validate the record/replay loop end to end.

The agent must create a file with exact content in the sandbox; the task
scores the resulting filesystem state, so a replayed run has to reproduce the
same tool behaviour in a fresh sandbox to earn the same reward.
"""

from __future__ import annotations

import json
import logging
from typing import Any

from pydantic import Field

from uni_agent.tasks import Task, TaskConfig, TaskResult
from uni_agent.tasks.registry import register_task

logger = logging.getLogger(__name__)


class ReplaySmokeTaskConfig(TaskConfig):
    name: str = "replay_smoke"
    workdir: str = "/tmp/replay-smoke"
    file_name: str = "hello.txt"
    expected_content: str = "replay-smoke-ok"
    eval_timeout: float = Field(default=60.0, description="unused placeholder for symmetry with SWE tasks")


@register_task("replay_smoke")
class ReplaySmokeTask(Task):
    name = "replay_smoke"
    config_model = ReplaySmokeTaskConfig

    async def run(self) -> TaskResult:
        cfg: ReplaySmokeTaskConfig = self.config
        async with self.build_sandbox() as sandbox:
            prepared = await sandbox.exec(["mkdir", "-p", cfg.workdir])
            if prepared.exit_code != 0:
                return TaskResult(
                    reward=0.0,
                    accuracy=0.0,
                    finished=False,
                    extra_info={"error": f"mkdir {cfg.workdir} failed: {prepared.stderr.strip()}"},
                )
            agent = self.build_agent()
            agent_result = await agent.run(sandbox=sandbox, messages=self.config.prompt, workdir=cfg.workdir)

            target = f"{cfg.workdir.rstrip('/')}/{cfg.file_name}"
            content: str | None = None
            read_error: str | None = None
            try:
                content = (await sandbox.read_file(target)).decode("utf-8", "replace")
            except Exception as exc:
                read_error = f"{type(exc).__name__}: {exc}"
            resolved = content == cfg.expected_content
            logger.info("replay_smoke: target=%s matches=%s", target, resolved)
            return TaskResult(
                reward=1.0 if resolved else 0.0,
                accuracy=1.0 if resolved else 0.0,
                finished=agent_result.finished,
                extra_info={
                    "target": target,
                    "file_content": content,
                    "file_matches": resolved,
                    "read_error": read_error,
                    "agent_info": _json_safe(agent_result.info),
                },
            )


def _json_safe(value: Any) -> dict[str, Any]:
    return json.loads(json.dumps(value, default=str))
