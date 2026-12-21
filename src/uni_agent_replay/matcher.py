"""Per-run matching of replay requests against recorded exchanges."""

from __future__ import annotations

from .models import ExchangeRecord, mark_retry_flags
from .protocols import RequestSummary


class ReplayMiss(Exception):
    """Raised when no recorded exchange matches a replay request."""


class ReplayRunState:
    """Match state for one replay run: immutable records plus a consumed set.

    One instance belongs to exactly one replay run id, so concurrent replays
    of the same recording never share cursors. ``match`` is synchronous, which
    makes it atomic under a single asyncio event loop.
    """

    def __init__(self, run_id: str, records: list[ExchangeRecord], *, skip_retry: bool = True):
        self.run_id = run_id
        self._by_index: dict[int, ExchangeRecord] = {}
        self._by_key: dict[tuple[str, str], list[int]] = {}
        self.skip_retry = skip_retry
        # Effective retry flags: trust recorded retry=True, and recompute from
        # timestamps for legacy recordings that predate the attempt/retry field.
        mark_retry_flags(records)
        effective = [r for r in records if not (skip_retry and r.retry)]
        self._skipped_retries = len(records) - len(effective)
        for record in sorted(effective, key=lambda r: r.index):
            self._by_index[record.index] = record
            self._by_key.setdefault((record.summary_kind, record.summary), []).append(record.index)
        self._consumed: set[int] = set()

    @property
    def total(self) -> int:
        return len(self._by_index)

    @property
    def skipped_retries(self) -> int:
        return self._skipped_retries

    @property
    def consumed_count(self) -> int:
        return len(self._consumed)

    @property
    def remaining_count(self) -> int:
        return self.total - self.consumed_count

    def match(self, summary: RequestSummary) -> ExchangeRecord:
        """Consume and return the recorded exchange for this request.

        Prefers exchanges that arrive after everything consumed so far (the
        natural order of a sequential agent); falls back to the earliest
        remaining candidate when the replay interleaves requests differently.
        Fails closed when nothing matches.
        """
        key = (summary.kind, summary.digest)
        candidates = [i for i in self._by_key.get(key, ()) if i not in self._consumed]
        if not candidates:
            raise ReplayMiss(
                f"no recorded exchange matches kind={summary.kind} digest={summary.digest[:12]} "
                f"model={summary.model!r} path-mismatch-or-new-request"
            )
        max_consumed = max(self._consumed, default=-1)
        forward = [i for i in candidates if i > max_consumed]
        index = min(forward) if forward else min(candidates)
        self._consumed.add(index)
        return self._by_index[index]
