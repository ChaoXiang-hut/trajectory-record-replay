"""Shared in-process run context registry for lazy run creation.

The real training framework calls the LLM backend with a session id
(``session-sample-{i}-rollout-{k}-{uuid}``) and does not pre-declare runs to the
recording writer.  A tiny hook (task_runner) notes the sample/task metadata here
keyed by session id; ``RecordingWriter.ensure_run`` picks it up when it lazily
creates the run directory.
"""

from __future__ import annotations

import re
from typing import Any

_CONTEXT: dict[str, dict[str, Any]] = {}

_SESSION_RE = re.compile(r"^session-sample-(\d+)-rollout-(\d+)-[0-9a-f-]+$")


def note_run_context(run_id: str, **meta: Any) -> None:
    entry = _CONTEXT.setdefault(str(run_id), {})
    for key, value in meta.items():
        if value is not None:
            entry[key] = value


def get_run_context(run_id: str) -> dict[str, Any]:
    return dict(_CONTEXT.get(str(run_id), {}))


def pop_run_context(run_id: str) -> dict[str, Any]:
    return _CONTEXT.pop(str(run_id), {})


def session_run_id(session_id: str) -> str:
    """Map a real framework session id to a stable recording run id.

    ``session-sample-7-rollout-1-<uuid>`` -> ``sample7-rollout1`` so recording
    and replay of the same sample/rollout slot share one run id even though the
    framework appends a fresh uuid per run.  Other ids are returned unchanged.
    """
    m = _SESSION_RE.match(str(session_id))
    if m:
        return f"sample{m.group(1)}-rollout{m.group(2)}"
    return str(session_id)


def find_context_for_run_id(run_id: str) -> dict[str, Any]:
    """Context for a normalized run id, also checking raw session-id keys."""
    ctx = _CONTEXT.get(str(run_id))
    if ctx:
        return dict(ctx)
    for key, value in _CONTEXT.items():
        if session_run_id(key) == str(run_id):
            return dict(value)
    return {}
