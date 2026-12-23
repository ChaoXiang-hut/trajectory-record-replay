"""On-disk recording layout, atomic writes, and verified loading.

Layout::

    recordings/<recording_id>/
        manifest.json
        runs/<run_id>/
            run.json                  # model-free task context
            exchanges.jsonl            # one ExchangeRecord per model request
            blobs/req-000001.bin       # raw request body
            blobs/resp-000001.bin      # raw response body (streamed tee)
            blobs/resp-000001.chunks.json  # read-block offsets/lengths/mono times
            outcome.json               # TaskResult + timings + boundary stats

``manifest.json`` exists only after a successful finalize, and its
``complete`` flag reflects exchange completeness, so a crashed or truncated
recording simply fails to load.
"""

from __future__ import annotations

import asyncio
import atexit
import contextlib
import json
import logging
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .canonical import sha256_bytes
from .models import (
    SCHEMA_VERSION,
    ChunkRecord,
    ExchangeRecord,
    Manifest,
    RunMeta,
    RunOutcome,
    RunSummary,
    mark_retry_flags,
    now_iso,
    validate_run_id,
)

logger = logging.getLogger(__name__)

_RUN_FILE = "run.json"
_EXCHANGES_FILE = "exchanges.jsonl"
_OUTCOME_FILE = "outcome.json"
_MANIFEST_FILE = "manifest.json"


def _atomic_write_bytes(path: Path, data: bytes, *, sync: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            if sync:
                fh.flush()
                os.fsync(fh.fileno())
        os.replace(tmp, path)
        if sync:
            _fsync_dir(path.parent)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise


def _atomic_write_json(path: Path, value: Any, *, sync: bool = False) -> None:
    text = json.dumps(value, ensure_ascii=False, indent=2, default=str) + "\n"
    _atomic_write_bytes(path, text.encode("utf-8"), sync=sync)


def _fsync_dir(path: Path) -> None:
    """Persist renames/creations in ``path`` (best effort; not every filesystem allows it)."""
    with contextlib.suppress(OSError):
        fd = os.open(path, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def _read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"missing recording file: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ValueError(f"corrupt JSON in {path}: {exc}") from exc


class RunWriter:
    """Appends one run's exchanges; owns the per-run arrival index."""

    def __init__(self, run_dir: Path, meta: RunMeta):
        validate_run_id(meta.run_id)
        self.run_dir = run_dir
        self.blobs_dir = run_dir / "blobs"
        run_dir.mkdir(parents=True, exist_ok=False)
        self.blobs_dir.mkdir()
        _atomic_write_json(run_dir / _RUN_FILE, meta.as_dict())
        self._meta = meta
        self._lock = asyncio.Lock()
        self._commit_lock = asyncio.Lock()
        self._next_index = 0
        self._records: list[ExchangeRecord] = []
        self._poisoned = False

    async def next_index(self) -> int:
        async with self._lock:
            index = self._next_index
            self._next_index += 1
            return index

    def response_part_path(self, index: int) -> Path:
        return self.blobs_dir / f"resp-{index:06d}.bin.part"

    def promote_response(self, index: int) -> None:
        """Move a fully received response into place (atomic publish)."""
        os.replace(self.response_part_path(index), self.blobs_dir / f"resp-{index:06d}.bin")
        _fsync_dir(self.blobs_dir)

    def discard_response(self, index: int) -> None:
        with contextlib.suppress(OSError):
            self.response_part_path(index).unlink()

    def mark_poisoned(self, reason: str | None = None) -> None:
        """Flag this run as unreliably persisted; finalize will mark it incomplete."""
        self._poisoned = True
        logger.error("run %s: recording poisoned%s", self._meta.run_id, f" ({reason})" if reason else "")

    async def commit_exchange(
        self,
        record: ExchangeRecord,
        request_body: bytes,
        chunks: list[ChunkRecord] | None = None,
    ) -> None:
        """Persist request blob + chunk metadata, then append the index line.

        The JSONL append comes last so a reader never sees an exchange whose
        blobs are still missing. The per-run lock serializes writers, keeping
        the append and the blob writes ordered for concurrent requests.
        """
        req_blob = self.blobs_dir / f"req-{record.index:06d}.bin"
        chunks_blob = self.blobs_dir / f"resp-{record.index:06d}.chunks.json"
        payload = [c.as_dict() for c in chunks] if chunks else None
        line = json.dumps(record.as_dict(), ensure_ascii=False, separators=(",", ":")) + "\n"
        async with self._commit_lock:  # separate from the index lock: a slow fsync never blocks new arrivals
            await asyncio.to_thread(
                _write_exchange_files,
                req_blob,
                chunks_blob,
                request_body,
                payload,
                line,
                self.run_dir / _EXCHANGES_FILE,
            )
        self._records.append(record)

    def write_outcome(self, outcome: RunOutcome) -> None:
        _atomic_write_json(self.run_dir / _OUTCOME_FILE, outcome.as_dict())

    def all_exchanges_complete(self) -> bool:
        # Fail-closed invariant: every assigned arrival index must have a
        # committed record, and all committed records must be complete. A
        # lost or half-persisted exchange (crash, disk error, cancellation)
        # can never produce a replayable "complete" recording.
        if self._poisoned:
            return False
        return self._next_index == len(self._records) and all(r.complete for r in self._records)

    def duplicate_digests(self) -> list[str]:
        """Request summaries that repeat within this run.

        Repeats mean a non-deterministic or retried request shape; replay will
        consume them in recorded order, which callers may want to know about.
        """
        seen: set[tuple[str, str]] = set()
        dupes: list[str] = []
        for record in self._records:
            key = (record.summary_kind, record.summary)
            if key in seen and record.summary not in dupes:
                dupes.append(record.summary)
            seen.add(key)
        return dupes

    def finalize_records(self) -> None:
        """Compute retry flags and rewrite exchanges.jsonl with attempt/retry fields."""
        marked = mark_retry_flags(self._records)
        path = self.run_dir / _EXCHANGES_FILE
        lines = "".join(
            json.dumps(r.as_dict(), ensure_ascii=False, separators=(",", ":")) + "\n" for r in self._records
        )
        _atomic_write_bytes(path, lines.encode("utf-8"), sync=True)
        if marked:
            logger.info(
                "run %s: %d retry exchange(s) marked (attempt>1, skipped on replay): %s",
                self._meta.run_id,
                len(marked),
                marked[:10],
            )

    def summary(self, outcome: RunOutcome | None) -> RunSummary:
        return RunSummary(
            run_id=self._meta.run_id,
            complete=self.all_exchanges_complete(),
            exchange_count=len(self._records),
            request_bytes=sum(r.request_bytes for r in self._records),
            response_bytes=sum(r.response_bytes for r in self._records),
            reward=outcome.reward if outcome is not None else None,
            finished=outcome.finished if outcome is not None else None,
            error=outcome.error if outcome is not None else None,
        )


def _write_exchange_files(
    req_blob: Path,
    chunks_blob: Path,
    request_body: bytes,
    chunks_payload: list[dict] | None,
    line: str,
    exchanges_path: Path,
) -> None:
    # fsync blobs before the JSONL line lands: the "line implies blobs" order
    # must survive power loss, not just process death.
    _atomic_write_bytes(req_blob, request_body, sync=True)
    if chunks_payload:
        _atomic_write_json(chunks_blob, chunks_payload, sync=True)
    with open(exchanges_path, "a", encoding="utf-8") as fh:
        fh.write(line)
        fh.flush()
        os.fsync(fh.fileno())


class RecordingWriter:
    """Creates one recording under ``<root>/<recording_id>/``.

    Runs may be pre-declared with ``begin_run`` (job mode) or created lazily
    with ``ensure_run`` (real framework mode, keyed by gateway session id).
    A lazy writer registers an ``atexit`` finalize so the manifest lands when
    the training process exits; explicit ``finalize`` stays idempotent.
    """

    def __init__(self, root: Path, recording_id: str, manifest: Manifest, *, auto_finalize: bool = True):
        validate_run_id(recording_id)
        self.root = Path(root)
        self.recording_id = recording_id
        self.dir = self.root / recording_id
        self._runs_dir = self.dir / "runs"
        if (self.dir / _MANIFEST_FILE).exists():
            raise FileExistsError(f"recording already finalized at {self.dir}")
        self._runs_dir.mkdir(parents=True, exist_ok=False)
        self._manifest = manifest
        self._runs: dict[str, RunWriter] = {}
        self._finalized = False
        if auto_finalize:
            atexit.register(self._finalize_on_exit)

    def _finalize_on_exit(self) -> None:
        if self._finalized:
            return
        try:
            self.flush_manifest()
            self.finalize()
        except Exception:  # never mask the real exit status
            logger.exception("recording %s: atexit finalize failed", self.recording_id)

    def begin_run(self, meta: RunMeta) -> RunWriter:
        if meta.run_id in self._runs:
            raise ValueError(f"run {meta.run_id!r} already started")
        writer = RunWriter(self._runs_dir / meta.run_id, meta)
        self._runs[meta.run_id] = writer
        return writer

    def ensure_run(self, run_id: str, meta: RunMeta | None = None) -> RunWriter:
        """Return the run writer, creating it lazily from the run-context registry."""
        existing = self._runs.get(run_id)
        if existing is not None:
            return existing
        if meta is None:
            from .run_context import get_run_context

            ctx = get_run_context(run_id)
            if not ctx:
                # Framework session ids carry a fresh uuid; the context was
                # noted under the raw session id before normalization.

                from .run_context import find_context_for_run_id

                ctx = find_context_for_run_id(run_id)
            task_config = ctx.get("task_config") if isinstance(ctx.get("task_config"), dict) else {}
            if not task_config:
                task_config = {"name": ctx.get("task_name") or "unknown", "prompt": ctx.get("prompt")}
            meta = RunMeta(
                run_id=run_id,
                created_at=now_iso(),
                task_config=task_config,
                model_name=ctx.get("model_name"),
                agent_name=ctx.get("agent_name"),
                notes={k: v for k, v in ctx.items() if k not in {"task_config", "model_name", "agent_name"}},
            )
        return self.begin_run(meta)

    def run(self, run_id: str) -> RunWriter:
        try:
            return self._runs[run_id]
        except KeyError:
            raise KeyError(f"unknown run {run_id!r}") from None

    def flush_manifest(self) -> Path:
        """Write an intermediate manifest (complete=False) so partial progress is visible."""
        self._manifest.runs = [self._runs[run_id].summary(None) for run_id in sorted(self._runs)]
        self._manifest.complete = False
        path = self.dir / _MANIFEST_FILE
        _atomic_write_json(path, self._manifest.as_dict())
        return path

    def finalize(self, outcomes: dict[str, RunOutcome] | None = None) -> Path:
        """Write the manifest; the recording is replayable only after this."""
        if self._finalized and (self.dir / _MANIFEST_FILE).exists():
            return self.dir / _MANIFEST_FILE
        outcomes = outcomes or {}
        for run_id, run_writer in self._runs.items():
            run_writer.finalize_records()
            dupes = run_writer.duplicate_digests()
            if dupes:
                logger.warning(
                    "run %s: %d request summary digest(s) repeat (non-deterministic or retried "
                    "requests); replay will consume them in recorded order",
                    run_id,
                    len(dupes),
                )
        self._manifest.runs = [self._runs[run_id].summary(outcomes.get(run_id)) for run_id in sorted(self._runs)]
        self._manifest.complete = all(r.complete for r in self._manifest.runs)
        path = self.dir / _MANIFEST_FILE
        _atomic_write_json(path, self._manifest.as_dict())
        self._finalized = True
        return path


@dataclass(frozen=True)
class LoadedExchange:
    record: ExchangeRecord
    run_dir: Path

    @property
    def request_blob(self) -> Path:
        return self.run_dir / "blobs" / f"req-{self.record.index:06d}.bin"

    @property
    def response_blob(self) -> Path:
        return self.run_dir / "blobs" / f"resp-{self.record.index:06d}.bin"


class Recording:
    """A verified, read-only view of one finalized recording."""

    def __init__(
        self,
        *,
        root: Path,
        manifest: Manifest,
        exchanges: dict[str, list[LoadedExchange]],
        metas: dict[str, RunMeta],
        outcomes: dict[str, RunOutcome],
        verified: bool = True,
    ):
        self.root = root
        self.manifest = manifest
        self._exchanges = exchanges
        self._metas = metas
        self._outcomes = outcomes
        self._verified = verified

    @property
    def verified(self) -> bool:
        """Whether blob hashes were checked at load time (replay may skip re-hashing)."""
        return self._verified

    @property
    def recording_id(self) -> str:
        return self.manifest.recording_id

    def run_ids(self) -> list[str]:
        return sorted(self._exchanges)

    def run_meta(self, run_id: str) -> RunMeta:
        try:
            return self._metas[run_id]
        except KeyError:
            raise KeyError(f"unknown run {run_id!r} in recording {self.recording_id}") from None

    def outcome(self, run_id: str) -> RunOutcome | None:
        return self._outcomes.get(run_id)

    def exchanges(self, run_id: str) -> list[LoadedExchange]:
        try:
            return self._exchanges[run_id]
        except KeyError:
            raise KeyError(f"unknown run {run_id!r} in recording {self.recording_id}") from None

    def read_request(self, run_id: str, index: int) -> bytes:
        return self._exchange_by_index(run_id, index).request_blob.read_bytes()

    def read_response(self, run_id: str, index: int) -> bytes:
        return self._exchange_by_index(run_id, index).response_blob.read_bytes()

    def _exchange_by_index(self, run_id: str, index: int) -> LoadedExchange:
        for exchange in self.exchanges(run_id):
            if exchange.record.index == index:
                return exchange
        raise KeyError(f"run {run_id!r}: no exchange with index {index}")

    @classmethod
    def load(
        cls,
        root: Path,
        recording_id: str,
        *,
        verify: bool = True,
        allow_incomplete: bool = False,
        include_incomplete: bool = False,
    ) -> Recording:
        """Load a recording.

        ``allow_incomplete=True`` tolerates runs whose manifest entry is not
        complete (e.g. a run whose upstream request failed and was retried, so
        the failed attempt has no response blob). Exchanges that never
        completed are dropped from the replay state (they have no response to
        serve); the retry attempts remain. A recording whose manifest is
        complete behaves exactly as before.

        ``include_incomplete=True`` (implies ``allow_incomplete``) keeps the
        incomplete exchanges instead of dropping them. The replay client then
        reproduces the recorded upstream failure (after the recorded latency)
        so the agent observes the same error and retry path as during the
        recording. Used for high-fidelity replay (``--replay-errors``).
        """
        if include_incomplete:
            allow_incomplete = True
        validate_run_id(recording_id)  # also guards Path(root) / recording_id against traversal
        base = Path(root) / recording_id
        manifest = Manifest.from_dict(_read_json(base / _MANIFEST_FILE))
        if manifest.schema_version != SCHEMA_VERSION:
            raise ValueError(f"unsupported recording schema {manifest.schema_version} (expected {SCHEMA_VERSION})")
        if not manifest.complete and not allow_incomplete:
            raise ValueError(f"recording {recording_id!r} is not complete")

        exchanges: dict[str, list[LoadedExchange]] = {}
        metas: dict[str, RunMeta] = {}
        outcomes: dict[str, RunOutcome] = {}
        runs_dir = base / "runs"
        for run_dir in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
            run_id = run_dir.name
            records: list[ExchangeRecord] = []
            exchanges_path = run_dir / _EXCHANGES_FILE
            if exchanges_path.exists():
                for line_no, line in enumerate(exchanges_path.read_text(encoding="utf-8").splitlines(), 1):
                    if not line.strip():
                        continue
                    try:
                        records.append(ExchangeRecord.from_dict(json.loads(line)))
                    except (ValueError, TypeError) as exc:
                        raise ValueError(f"{exchanges_path}:{line_no}: corrupt exchange record: {exc}") from exc
            records.sort(key=lambda r: r.index)
            if allow_incomplete and not include_incomplete:
                # Drop attempts that never completed (no response blob); keep
                # the original index so blob file names (req/resp-NNNNNN.bin)
                # still resolve.
                records = [r for r in records if r.complete]
                if not records:
                    continue
            elif not allow_incomplete:
                if [r.index for r in records] != list(range(len(records))):
                    raise ValueError(f"run {run_id}: exchange indices are not contiguous")
            loaded = [LoadedExchange(record=r, run_dir=run_dir) for r in records]
            for exchange in loaded:
                if exchange.record.complete:
                    _verify_blobs(run_id, exchange, verify=verify)
                else:
                    # Incomplete exchanges have no response blob; the request
                    # blob still must exist for integrity.
                    if not exchange.request_blob.exists():
                        raise ValueError(f"run {run_id}: exchange {exchange.record.index}: missing request blob")
            exchanges[run_id] = loaded
            metas[run_id] = RunMeta.from_dict(_read_json(run_dir / _RUN_FILE))
            outcome_path = run_dir / _OUTCOME_FILE
            if outcome_path.exists():
                outcomes[run_id] = RunOutcome.from_dict(_read_json(outcome_path))
        return cls(
            root=Path(root), manifest=manifest, exchanges=exchanges, metas=metas, outcomes=outcomes, verified=verify
        )


def _verify_blobs(run_id: str, exchange: LoadedExchange, *, verify: bool) -> None:
    record = exchange.record
    for label, path, expected_bytes, expected_sha in (
        ("request", exchange.request_blob, record.request_bytes, record.request_sha256),
        ("response", exchange.response_blob, record.response_bytes, record.response_sha256),
    ):
        if not path.exists():
            raise ValueError(f"run {run_id}: exchange {record.index}: missing {label} blob {path}")
        actual_bytes = path.stat().st_size
        if actual_bytes != expected_bytes:
            raise ValueError(f"exchange {record.index}: {label} blob size {actual_bytes} != recorded {expected_bytes}")
        if verify and expected_sha:
            actual_sha = sha256_bytes(path.read_bytes())
            if actual_sha != expected_sha:
                raise ValueError(f"exchange {record.index}: {label} blob hash mismatch")
