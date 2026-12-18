"""Dataset input and path relocation."""

from __future__ import annotations

import json

from uni_agent_replay.cli import _load_dataset


def test_dataset_rows_become_specs(tmp_path):
    rows = [
        {
            "prompt": [{"role": "user", "content": "do it"}],
            "extra_info": {"tools_kwargs": {"task": {"name": "replay_smoke", "sandbox": {"provider": "local"}}}},
        },
        {"extra_info": {"tools_kwargs": {"task": {"name": "other"}}}},
    ]
    path = tmp_path / "dataset.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    job = _load_dataset(path, model_name="m", timeout_s=60)
    assert [s["run_id"] for s in job["specs"]] == ["run-0001", "run-0002"]
    assert job["specs"][0]["task_config"]["prompt"] == [{"role": "user", "content": "do it"}]
    assert "prompt" not in job["specs"][1]["task_config"]


def test_dataset_rejects_rows_without_task(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps({"prompt": []}) + "\n", encoding="utf-8")
    try:
        _load_dataset(path, None, None)
    except SystemExit as exc:
        assert "tools_kwargs.task" in str(exc)
    else:
        raise AssertionError("expected SystemExit")
