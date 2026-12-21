"""The model boundary server: records or replays agent model traffic.

Record mode is a transparent reverse proxy in front of a real model endpoint:
request and response bodies are teed to disk while responses stream through to
the agent unchanged. Replay mode has no upstream at all; it answers from the
recording and fails closed on anything it cannot match.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import os
import time
from collections.abc import Mapping
from typing import Any

import aiohttp
from aiohttp import web

from .canonical import sha256_bytes
from .httpapp import AppServer
from .matcher import ReplayMiss, ReplayRunState
from .models import ChunkRecord, ExchangeRecord, mark_retry_flags
from .protocols import summarize_request
from .store import Recording, RecordingWriter

logger = logging.getLogger(__name__)

#: Long transcripts make large bodies; refuse the 1 MiB aiohttp default.
_MAX_BODY_BYTES = 512 * 1024 * 1024
_SSE_TAIL_WINDOW = 64
_HOP_BY_HOP = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "te",
        "trailer",
        "transfer-encoding",
        "upgrade",
    }
)
#: Request headers never forwarded upstream: hop-by-hop, per-hop framing,
#: and credentials (the real token is injected from process memory instead).
_REQUEST_HEADER_DROP = _HOP_BY_HOP | {"host", "content-length", "authorization", "cookie"}
#: Response headers never forwarded back to the agent.
_RESPONSE_HEADER_DROP = _HOP_BY_HOP | {"content-length"}
_LOOPBACK = {"127.0.0.1", "localhost", "::1"}


def _error(status: int, message: str, *, kind: str = "error") -> web.Response:
    return web.json_response({"error": {"type": kind, "message": message}}, status=status)


def _full_path(request: web.Request, tail: str) -> str:
    path = "/" + tail
    if request.query_string:
        path += "?" + request.query_string
    return path


def _is_sse(content_type: str | None) -> bool:
    return (content_type or "").split(";", 1)[0].strip().lower() == "text/event-stream"


def _filter_headers(headers, drop: frozenset[str]) -> dict[str, str]:
    return {k: v for k, v in headers.items() if k.lower() not in drop}


def _require_token_when_exposed(host: str, token: str | None) -> None:
    """A boundary without auth must not be reachable off-host."""
    if token is None and host not in _LOOPBACK:
        raise ValueError(
            f"refusing to serve without a token on {host!r}: set --boundary-token "
            "(UNI_REPLAY_BOUNDARY_TOKEN) or bind a loopback interface"
        )


class RecordBoundary:
    """Reverse proxy in front of a real model endpoint that tees exchanges.

    The agent's ``base_url`` points at ``/rec/<run_id>/v1`` on this server;
    requests are forwarded to ``upstream_base`` (auth injected from process
    memory, never read from disk) while response bodies stream to the agent
    and to the recording at the same time.
    """

    def __init__(
        self,
        writer: RecordingWriter,
        upstream_base: str,
        *,
        auth_token: str | None = None,
        boundary_token: str | None = None,
        upstream_timeout: float = 600.0,
    ) -> None:
        self._writer = writer
        self._upstream_base = upstream_base.rstrip("/")
        self._auth_token = auth_token
        self._token = boundary_token
        self._session: aiohttp.ClientSession | None = None
        self._timeout = aiohttp.ClientTimeout(total=upstream_timeout)
        self._stats: dict[str, dict[str, int]] = {}
        self._server = AppServer(web.Application(client_max_size=_MAX_BODY_BYTES))
        self._server.app.router.add_get("/healthz", self._health)
        self._server.app.router.add_get("/stats", self._stats_handler)
        self._server.app.router.add_route("*", "/rec/{run_id}/v1/{tail:.*}", self._handle)
        self._server.app.on_shutdown.append(self._on_shutdown)

    async def start(self, host: str = "127.0.0.1", port: int = 0) -> str:
        _require_token_when_exposed(host, self._token)
        return await self._server.start(host, port)

    async def stop(self) -> None:
        await self._server.stop()

    def stats(self) -> dict[str, dict[str, int]]:
        return {run_id: dict(s) for run_id, s in self._stats.items()}

    async def _on_shutdown(self, _app: web.Application) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()

    async def _health(self, _request: web.Request) -> web.Response:
        return web.json_response({"mode": "record", "ready": True})

    async def _stats_handler(self, _request: web.Request) -> web.Response:
        if (unauthorized := self._unauthorized(_request)) is not None:
            return unauthorized
        return web.json_response(self.stats())

    def _unauthorized(self, request: web.Request) -> web.Response | None:
        if self._token is None:
            return None
        if request.headers.get("Authorization") == f"Bearer {self._token}":
            return None
        return _error(401, "missing or invalid bearer token", kind="unauthorized")

    async def _client(self) -> aiohttp.ClientSession:
        # auto_decompress=False keeps the upstream bytes (and Content-Encoding)
        # exactly as received, so replay can serve them unchanged.
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=self._timeout, auto_decompress=False)
        return self._session

    def _note(self, run_id: str, complete: bool, status: int = 0) -> None:
        entry = self._stats.setdefault(run_id, {"exchanges": 0, "incomplete": 0, "error_responses": 0})
        entry["exchanges"] += 1
        if not complete:
            entry["incomplete"] += 1
        if status >= 400:
            entry["error_responses"] += 1

    async def _commit_incomplete(
        self, run_id: str, run_writer, record: ExchangeRecord, body: bytes, chunks: list[ChunkRecord]
    ) -> None:
        """Persist a failed exchange; a persistence failure poisons the run."""
        try:
            await run_writer.commit_exchange(record, body, chunks)
        except Exception:
            run_writer.mark_poisoned(f"could not persist exchange {record.index}")
            logger.exception("run %s: failed to persist exchange %d", run_id, record.index)

    async def _handle(self, request: web.Request) -> web.StreamResponse:
        if (unauthorized := self._unauthorized(request)) is not None:
            return unauthorized
        run_id = request.match_info["run_id"]
        path = _full_path(request, request.match_info.get("tail") or "")
        try:
            run_writer = self._writer.run(run_id)
        except KeyError:
            return _error(404, f"unknown run {run_id!r}", kind="unknown_run")

        body = await request.read()
        started = time.time()
        index = await run_writer.next_index()
        content_type = request.headers.get("Content-Type")
        summary = await asyncio.to_thread(summarize_request, request.method, path, body, content_type)
        record = ExchangeRecord(
            index=index,
            method=request.method,
            path=path,
            summary_kind=summary.kind,
            summary=summary.digest,
            request_bytes=len(body),
            request_sha256=sha256_bytes(body),
            request_content_type=content_type,
            response_status=0,
            response_bytes=0,
            response_sha256="",
            response_content_type=None,
            response_content_encoding=None,
            started_at=started,
            request_done_at=time.time(),
            upstream_started_at=None,
            upstream_done_at=None,
            complete=False,
        )

        client = await self._client()
        headers = _filter_headers(request.headers, _REQUEST_HEADER_DROP)
        if self._auth_token:
            headers["Authorization"] = f"Bearer {self._auth_token}"
        elif authorization := request.headers.get("Authorization"):
            headers["Authorization"] = authorization

        part_path = run_writer.response_part_path(index)
        response: web.StreamResponse | None = None
        chunks: list[ChunkRecord] = []
        hasher = hashlib.sha256()
        total = 0
        tail = bytearray()  # last bytes seen, to verify SSE termination
        try:
            async with client.request(
                request.method, self._upstream_base + path, data=body, headers=headers
            ) as upstream:
                record.upstream_started_at = time.time()
                record.response_status = upstream.status
                record.response_content_type = upstream.headers.get("Content-Type")
                record.response_content_encoding = upstream.headers.get("Content-Encoding")
                out_headers = _filter_headers(upstream.headers, _RESPONSE_HEADER_DROP)
                response = web.StreamResponse(status=upstream.status, headers=out_headers)
                await response.prepare(request)
                with open(part_path, "wb") as part:
                    async for chunk in upstream.content.iter_any():
                        part.write(chunk)
                        hasher.update(chunk)
                        chunks.append(ChunkRecord(offset=total, length=len(chunk), mono_ns=time.monotonic_ns()))
                        total += len(chunk)
                        tail.extend(chunk)
                        del tail[:-_SSE_TAIL_WINDOW]
                        await response.write(chunk)
                    part.flush()
                    os.fsync(part.fileno())  # the JSONL line must never outlive the blob
                await response.write_eof()
                record.upstream_done_at = time.time()
            # Completion bookkeeping lives inside the try so the finally below
            # observes the final flags (and never discards a healthy .part).
            record.response_bytes = total
            record.response_sha256 = hasher.hexdigest()
            record.chunk_count = len(chunks)
            # A close-delimited SSE stream that ends without the terminal
            # [DONE] sentinel is indistinguishable from a truncated one at the
            # transport layer; treat it as incomplete so it can never be
            # replayed as if it were whole. OpenAI-compatible streams send it.
            if _is_sse(record.response_content_type) and not bytes(tail).rstrip().endswith(b"[DONE]"):
                record.error = "sse response did not terminate with [DONE]; stream may be truncated"
                logger.warning("run %s exchange %d: %s", run_id, index, record.error)
            else:
                record.complete = True
            run_writer.promote_response(index)
            await run_writer.commit_exchange(record, body, chunks)
            self._note(run_id, record.complete, record.response_status)
            return response
        except (aiohttp.ClientError, asyncio.TimeoutError) as exc:
            record.error = f"upstream {type(exc).__name__}: {exc}"
            await self._commit_incomplete(run_id, run_writer, record, body, chunks)
            self._note(run_id, False, record.response_status)
            if response is None:
                return _error(502, record.error, kind="upstream_error")
            raise  # mid-stream: dropping the connection shows the truncation
        except ConnectionError as exc:
            record.error = f"client {type(exc).__name__}: {exc}"
            await self._commit_incomplete(run_id, run_writer, record, body, chunks)
            self._note(run_id, False, record.response_status)
            raise
        except asyncio.CancelledError:
            # Shutdown/disconnect cancellation: no commit attempt (the index
            # hole makes finalize mark this run incomplete); drop the blob.
            raise
        except Exception as exc:
            # Unexpected failure (malformed request, disk error, ...): record
            # the evidence and fail closed via the incomplete path.
            record.error = f"internal {type(exc).__name__}: {exc}"
            await self._commit_incomplete(run_id, run_writer, record, body, chunks)
            self._note(run_id, False, record.response_status)
            raise
        finally:
            if not record.complete:
                run_writer.discard_response(index)  # idempotent; cleans the .part on any failed path


class ReplayBoundary:
    """Serves recorded responses; fails closed on anything unmatched.

    The agent's ``base_url`` points at ``/rep/<recording_id>/<run_id>/v1``.
    ``run_map`` maps each replay run id to the recorded run it replays, which
    also gives every replica its own match state.
    """

    def __init__(
        self,
        recording: Recording,
        *,
        run_map: Mapping[str, str],
        boundary_token: str | None = None,
        relocate: Mapping[str, str] | None = None,
    ):
        self._recording = recording
        self._run_map = dict(run_map)
        self._recording_run_ids = set(recording.run_ids())
        self._states: dict[str, ReplayRunState] = {}
        self._totals: dict[str, int] = {}
        for replay_id, recorded_id in self._run_map.items():
            recs = [e.record for e in recording.exchanges(recorded_id)]
            mark_retry_flags(recs)
            self._totals[replay_id] = sum(1 for r in recs if not r.retry)
        self._miss_counts: dict[str, int] = {}
        self._miss_examples: dict[str, list[dict[str, Any]]] = {}
        # Per-request serving timeline (replay side): request arrival, servo
        # start (after any pacing sleep) and elapsed ms. Used to derive replay
        # model latency and inter-turn gaps without touching the recording.
        self._timeline: dict[str, list[dict[str, Any]]] = {}
        self._token = boundary_token
        self._pacing = False
        self._pacing_max_s = 0.0
        self._relocate = {old.encode(): new.encode() for old, new in (relocate or {}).items()}
        self._server = AppServer(web.Application(client_max_size=_MAX_BODY_BYTES))
        self._server.app.router.add_get("/healthz", self._health)
        self._server.app.router.add_get("/stats", self._stats_handler)
        self._server.app.router.add_route("*", "/rep/{recording_id}/{run_id}/v1/{tail:.*}", self._handle)

    async def start(self, host: str = "127.0.0.1", port: int = 0) -> str:
        _require_token_when_exposed(host, self._token)
        return await self._server.start(host, port)

    async def stop(self) -> None:
        await self._server.stop()

    def timing(self) -> dict[str, list[dict[str, Any]]]:
        """Per-run replay serving timeline: arrival, service start/end, pause."""
        out: dict[str, list[dict[str, Any]]] = {}
        for run_id, rows in self._timeline.items():
            out[run_id] = [dict(r) for r in sorted(rows, key=lambda r: r["started_at"])]
        return out

    def stats(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for replay_id in self._run_map:
            state = self._states.get(replay_id)
            total = self._totals[replay_id]
            matched = state.consumed_count if state is not None else 0
            out[replay_id] = {
                "total": total,
                "matched": matched,
                "remaining": total - matched,
                "misses": self._miss_counts.get(replay_id, 0),
                "skipped_retries": (state.skipped_retries if state is not None else 0),
                "miss_examples": list(self._miss_examples.get(replay_id, [])),
            }
        return out

    async def _health(self, _request: web.Request) -> web.Response:
        return web.json_response({"mode": "replay", "ready": True, "recording": self._recording.recording_id})

    async def _stats_handler(self, _request: web.Request) -> web.Response:
        if (unauthorized := self._unauthorized(_request)) is not None:
            return unauthorized
        return web.json_response(self.stats())

    def _unauthorized(self, request: web.Request) -> web.Response | None:
        if self._token is None:
            return None
        if request.headers.get("Authorization") == f"Bearer {self._token}":
            return None
        return _error(401, "missing or invalid bearer token", kind="unauthorized")

    def _run_state(self, run_id: str) -> ReplayRunState | None:
        # No awaits inside: single-loop execution makes this atomic.
        state = self._states.get(run_id)
        if state is not None:
            return state
        recorded_id = self._run_map.get(run_id)
        if recorded_id is None or recorded_id not in self._recording_run_ids:
            return None
        state = ReplayRunState(run_id, [e.record for e in self._recording.exchanges(recorded_id)])
        self._states[run_id] = state
        return state

    def _record_miss(self, run_id: str, path: str, summary, message: str) -> None:
        self._miss_counts[run_id] = self._miss_counts.get(run_id, 0) + 1
        examples = self._miss_examples.setdefault(run_id, [])
        if len(examples) < 20:
            examples.append({"path": path, "kind": summary.kind, "digest": summary.digest[:16], "message": message})

    def enable_pacing(self, *, max_delay_s: float = 120.0) -> None:
        """Serve each exchange with its recorded model service time (clamped)."""
        self._pacing = True
        self._pacing_max_s = max_delay_s

    async def _handle(self, request: web.Request) -> web.Response:
        if (unauthorized := self._unauthorized(request)) is not None:
            return unauthorized
        recording_id = request.match_info["recording_id"]
        run_id = request.match_info["run_id"]
        path = _full_path(request, request.match_info.get("tail") or "")
        if recording_id != self._recording.recording_id:
            return _error(404, f"unknown recording {recording_id!r}", kind="unknown_recording")
        state = self._run_state(run_id)
        if state is None:
            return _error(404, f"unknown run {run_id!r} in recording {recording_id!r}", kind="unknown_run")

        arrived = time.time()
        body = await request.read()
        summary = await asyncio.to_thread(
            summarize_request, request.method, path, body, request.headers.get("Content-Type")
        )
        try:
            record = state.match(summary)
        except ReplayMiss as exc:
            self._record_miss(run_id, path, summary, str(exc))
            return _error(409, f"replay miss: {exc}", kind="replay_miss")

        pause_ms = 0.0
        if self._pacing and record.upstream_done_at is not None and record.started_at is not None:
            delay = min(record.upstream_done_at - record.started_at, self._pacing_max_s)
            if delay > 0:
                t0 = time.monotonic()
                await asyncio.sleep(delay)
                pause_ms = round((time.monotonic() - t0) * 1000.0, 2)

        blob = await asyncio.to_thread(self._recording.read_response, self._run_map[run_id], record.index)
        if self._relocate:
            # Explicit path rewrite for replays that run in a different workdir;
            # documented as a deliberate transform of the recorded bytes.
            for old, new in self._relocate.items():
                blob = blob.replace(old, new)
        # Load-time verification already hashed every blob; only re-hash when
        # the recording was loaded with --no-verify.
        if len(blob) != record.response_bytes or (
            not self._recording.verified and sha256_bytes(blob) != record.response_sha256
        ):
            return _error(
                500,
                f"response blob of exchange {record.index} failed the integrity check",
                kind="corrupt_recording",
            )
        headers: dict[str, str] = {}
        if record.response_content_type:
            headers["Content-Type"] = record.response_content_type
        if record.response_content_encoding:
            headers["Content-Encoding"] = record.response_content_encoding
        served = time.time()
        recorded_model_ms = None
        if record.upstream_done_at is not None and record.started_at is not None:
            recorded_model_ms = round((record.upstream_done_at - record.started_at) * 1000.0, 2)
        self._timeline.setdefault(run_id, []).append(
            {
                "index": record.index,
                "started_at": arrived,
                "served_at": served,
                "served_ms": round((served - arrived) * 1000.0 - pause_ms, 2),
                "recorded_model_ms": recorded_model_ms,
                "pacing_pause_ms": pause_ms,
                "status": record.response_status,
                "response_bytes": len(blob),
            }
        )
        return web.Response(status=record.response_status, headers=headers, body=blob)
