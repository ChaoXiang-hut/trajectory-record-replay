"""Replay selection validation (P0-2 regression tests)."""

from __future__ import annotations

import pytest

from uni_agent_replay.runner import build_replay_run_map


def test_single_replica_keeps_recorded_ids() -> None:
    assert build_replay_run_map(["a", "b"], 1) == {"a": "a", "b": "b"}


def test_replicas_get_distinct_ids() -> None:
    run_map = build_replay_run_map(["a"], 3)
    assert run_map == {"a-r1": "a", "a-r2": "a", "a-r3": "a"}


def test_duplicate_selection_is_rejected() -> None:
    with pytest.raises(ValueError, match="used twice"):
        build_replay_run_map(["a", "a"], 1)


def test_synthetic_ids_never_collide_with_selected_runs() -> None:
    # With replicas > 1 every selected run is suffixed uniformly, so a
    # synthetic id can never shadow another selected run's replay id.
    run_map = build_replay_run_map(["a", "a-r2"], 2)
    assert run_map == {
        "a-r1": "a",
        "a-r2": "a",
        "a-r2-r1": "a-r2",
        "a-r2-r2": "a-r2",
    }


def test_zero_replicas_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        build_replay_run_map(["a"], 0)
