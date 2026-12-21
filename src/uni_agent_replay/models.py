"""Serializable records describing a recording, its runs, and its exchanges."""

from __future__ import annotations

import dataclasses
import platform
import re
import sys
from dataclasses import dataclass, field, fields
from datetime import datetime, timezone
from typing import Any

SCHEMA_VERSION = 1

#: Run ids appear in URL paths and directory names; keep them single-segment.
RUN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def validate_run_id(run_id: str) -> str:
    if not RUN_ID_RE.fullmatch(run_id):
        raise ValueError(f"run id {run_id!r} must match {RUN_ID_RE.pattern} (URL-safe, no path separators)")
    return run_id


def _from(cls, data: dict[str, Any]):
    """Build a dataclass from a dict, ignoring unknown keys."""
    names = {f.name for f in fields(cls)}
    try:
        return cls(**{k: v for k, v in data.items() if k in names})
    except TypeError as exc:
        raise ValueError(f"cannot rebuild {cls.__name__} from its stored record: {exc}") from exc


@dataclass
class ChunkRecord:
    """One response read-block observed at the model boundary."""

    offset: int
    length: int
    mono_ns: int

    def as_dict(self) -> dict[str, Any]:
        return {"o": self.offset, "l": self.length, "m": self.mono_ns}


@dataclass
class ExchangeRecord:
    """Index line for one request/response pair that crossed the boundary.

    ``complete`` is False when the response did not finish (client disconnect,
    upstream failure); incomplete runs never become replayable recordings.
    """

    index: int
    method: str
    path: str
    summary_kind: str
    summary: str
    request_bytes: int
    request_sha256: str
    request_content_type: str | None
    response_status: int
    response_bytes: int
    response_sha256: str
    response_content_type: str | None
    response_content_encoding: str | None
    started_at: float
    request_done_at: float
    upstream_started_at: float | None
    upstream_done_at: float | None
    complete: bool
    error: str | None = None
    chunk_count: int = 0
    # Retry bookkeeping (set at recording finalize; old recordings may omit them,
    # in which case replay recomputes the same flags from the timestamps).
    #   attempt: 1-based order among exchanges sharing the same request summary,
    #            ordered by started_at.
    #   retry:   True if this attempt was superseded by a later retry that
    #            started before this one's response completed (a stream-idle
    #            retry, e.g. DSH's 300s timeout); replay skips these by default.
    attempt: int = 1
    retry: bool = False

    def as_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExchangeRecord:
        return _from(cls, data)


@dataclass
class RunMeta:
    """The model-free context of one recorded episode."""

    run_id: str
    created_at: str
    task_config: dict[str, Any]
    model_name: str | None = None
    agent_name: str | None = None
    notes: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunMeta:
        return _from(cls, data)


@dataclass
class RunOutcome:
    """What happened when a run spec was executed (record or replay)."""

    run_id: str
    reward: float | None = None
    accuracy: float | None = None
    finished: bool | None = None
    extra_info: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    started_at: float = 0.0
    ended_at: float = 0.0
    wall_s: float = 0.0
    log_path: str | None = None
    exchange_count: int = 0
    complete: bool = False
    boundary_stats: dict[str, Any] = field(default_factory=dict)
    #: Replay-only: per-request serving timeline from the replay boundary.
    timeline: list[dict[str, Any]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunOutcome:
        return _from(cls, data)


@dataclass
class RunSummary:
    """Per-run line inside the recording manifest."""

    run_id: str
    complete: bool
    exchange_count: int
    request_bytes: int
    response_bytes: int
    reward: float | None = None
    finished: bool | None = None
    error: str | None = None


@dataclass
class Manifest:
    """Recording-level header; written once, at finalize time."""

    schema_version: int
    recording_id: str
    created_at: str
    plugin_version: str
    uni_agent_commit: str | None
    python_version: str
    platform_str: str
    machine: str
    complete: bool = False
    runs: list[RunSummary] = field(default_factory=list)

    @classmethod
    def new(cls, recording_id: str, *, uni_agent_commit: str | None, plugin_version: str) -> Manifest:
        return cls(
            schema_version=SCHEMA_VERSION,
            recording_id=recording_id,
            created_at=now_iso(),
            plugin_version=plugin_version,
            uni_agent_commit=uni_agent_commit,
            python_version=sys.version.split()[0],
            platform_str=platform.platform(),
            machine=platform.machine(),
        )

    def as_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Manifest:
        manifest = _from(cls, data)
        manifest.runs = [
            RunSummary(**{k: v for k, v in r.items() if k in {f.name for f in fields(RunSummary)}})
            for r in manifest.runs
        ]
        return manifest


def mark_retry_flags(records: list[ExchangeRecord]) -> list[int]:
    """Compute attempt numbers and mark superseded retries in place.

    Exchanges sharing the same (summary_kind, summary) digest form a group.
    Sorted by started_at, an earlier attempt is marked ``retry=True`` (meaning
    "superseded, skip on replay") when a later attempt started before the
    earlier attempt's upstream response finished (or when the earlier attempt
    never completed). The last such overlapping attempt stays ``retry=False``:
    it is the one whose response the agent actually consumed.

    Returns the indices of records marked as retries.
    """
    from collections import defaultdict

    groups: dict[tuple[str, str], list[ExchangeRecord]] = defaultdict(list)
    for r in records:
        groups[(r.summary_kind, r.summary)].append(r)
    marked: list[int] = []
    for group in groups.values():
        group.sort(key=lambda r: r.started_at)
        n = len(group)
        for i, r in enumerate(group):
            r.attempt = i + 1
            r.retry = False
        for i in range(n - 1):
            r = group[i]
            nxt = group[i + 1]
            done = r.upstream_done_at
            overlapped = (not r.complete) or done is None or nxt.started_at < done
            # also superseded if any later attempt started before r finished
            if not overlapped:
                for later in group[i + 1 :]:
                    if later.started_at < (done or 0):
                        overlapped = True
                        break
            if overlapped:
                r.retry = True
                marked.append(r.index)
    return marked
