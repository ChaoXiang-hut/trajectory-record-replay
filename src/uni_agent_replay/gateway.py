"""Record / replay at the uni-agent Gateway <-> LLMServer boundary.

The plugin does **not** modify uni-agent.  uni-agent's ``GatewayActor`` owns
routing, adapters, the ``MessageCodec`` and ``GatewaySession``; it calls its
injected backend (normally ``verl.workers.rollout.llm_server.LLMServerClient``)
through one method::

    output = await backend.generate(request_id=session_id, prompt_ids=..., sampling_params=...,
                                    image_data=..., video_data=..., mm_processor_kwargs=...)
    # output: token_ids, log_probs, stop_reason, extra_fields, ...

This module supplies drop-in backends for that exact interface:

* :class:`RecordingLLMClient` — wraps the real backend, records every
  generation (prompt token ids + sampling params + ``TokenOutput``) as an
  ordinary ExchangeRecord, and returns the real output unchanged.
* :class:`ReplayLLMClient` — answers ``generate`` from a recording with no
  model at all; fails closed on anything it cannot match.
* :class:`HttpCompletionsLLMServerClient` — a stand-in LLMServerClient that
  posts token ids to a vLLM OpenAI-compatible ``/v1/completions`` endpoint
  (used when there is no Ray/verl replica pool, e.g. standalone smoke runs).

``record_runs_gateway`` / ``replay_runs_gateway`` drive the **real**
``uni_agent.gateway.gateway._GatewayActor`` (the same class ``GatewayManager``
spawns with Ray) in-process and call the real runner entry point
``uni_agent.framework.task_runner.run_task(session=handle, ...)`` per run, so
the agent, sandbox, codec, tool parser and session are all uni-agent's own.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import logging
import os
import re
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .canonical import canonical_json, digest_value, sha256_bytes
from .matcher import ReplayMiss, ReplayRunState
from .models import ExchangeRecord, RunMeta, RunOutcome, now_iso
from .protocols import RequestSummary
from .store import Recording, RecordingWriter

logger = logging.getLogger(__name__)

GATEWAY_PATH = "/gateway/generate"
GATEWAY_SUMMARY_KIND = "gw-token-v1"
DEFAULT_ALLOWED_SAMPLING_KEYS = frozenset({"temperature", "top_p", "top_k", "max_tokens", "stop"})

#: Tool observations are produced by the (fresh) sandbox on replay and may
#: differ textually; their content is masked out of the prompt digest just like
#: the HTTP-boundary summarizer ignores ``tool`` message content.
_TOOL_RESULT_RE = re.compile(r"<tool_result>.*?</tool_result>", re.DOTALL)


# ---------------------------------------------------------------------------
# TokenOutput-shaped view (same attributes GatewaySession reads)
# ---------------------------------------------------------------------------
@dataclass
class TokenOutputView:
    """Minimal ``TokenOutput`` shape consumed by ``GatewaySession``."""

    token_ids: list[int]
    log_probs: list[float] | None = None
    routed_experts: Any = None
    stop_reason: str | None = None
    num_preempted: int | None = None
    extra_fields: dict[str, Any] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "token_ids": list(self.token_ids),
            "log_probs": list(self.log_probs) if self.log_probs is not None else None,
            "stop_reason": self.stop_reason,
            "num_preempted": self.num_preempted,
            "extra_fields": dict(self.extra_fields or {}),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TokenOutputView:
        return cls(
            token_ids=[int(t) for t in data.get("token_ids") or []],
            log_probs=data.get("log_probs"),
            stop_reason=data.get("stop_reason"),
            num_preempted=data.get("num_preempted"),
            extra_fields=dict(data.get("extra_fields") or {}),
        )


# ---------------------------------------------------------------------------
# tokenizer + request summary
# ---------------------------------------------------------------------------
def load_tokenizer(tokenizer_path: str | os.PathLike[str] | None) -> Any:
    """Load the fast tokenizer (``tokenizer.json`` or its directory) for the codec."""
    if not tokenizer_path:
        return None
    path = Path(tokenizer_path)
    if path.is_dir():
        path = path / "tokenizer.json"
    from transformers import PreTrainedTokenizerFast

    return PreTrainedTokenizerFast(tokenizer_file=str(path))


def gateway_request_summary(
    prompt_ids: Sequence[int],
    sampling_params: Mapping[str, Any] | None,
    tokenizer: Any = None,
) -> RequestSummary:
    """Structural digest of one token-level generation request.

    With a tokenizer the prompt is decoded and ``<tool_result>…</tool_result>``
    bodies are blanked (sandbox observations may differ on replay while the
    conversation structure stays the same). Without one the raw token ids are
    hashed, which matches exact replay only.
    """
    if tokenizer is not None:
        text = tokenizer.decode(list(prompt_ids), skip_special_tokens=False)
        prompt_repr: Any = _TOOL_RESULT_RE.sub("<tool_result></tool_result>", text)
    else:
        prompt_repr = [int(t) for t in prompt_ids]
    digest = digest_value(
        {
            "path": GATEWAY_PATH,
            "prompt": prompt_repr,
            "sampling": dict(sampling_params or {}),
        }
    )
    return RequestSummary(kind=GATEWAY_SUMMARY_KIND, digest=digest, model=None, stream=None)


# ---------------------------------------------------------------------------
# RecordingLLMClient: wraps the real LLMServerClient and records
# ---------------------------------------------------------------------------
class RecordingLLMClient:
    """LLMServerClient-compatible backend that records every generation.

    Injected in place of the real LLMServerClient (``GatewayManager(llm_client=...)``
    or directly into ``_GatewayActor(config, backend)``).  Each ``generate`` call
    becomes an ExchangeRecord whose request blob is the JSON of
    ``{request_id, prompt_ids, sampling_params}`` and whose response blob is the
    JSON of the recorded ``TokenOutput`` (plus a ``usage`` block so the
    collector's token metrics work unchanged).
    """

    def __init__(
        self,
        inner: Any,
        writer: RecordingWriter,
        *,
        tokenizer: Any = None,
        model_name: str | None = None,
        supports_agent_context: bool | None = None,
        lazy_runs: bool = True,
    ) -> None:
        self._inner = inner
        self._writer = writer
        self._tokenizer = tokenizer
        self._model_name = model_name
        # Preserve whatever the real client advertises so the gateway does not
        # change behaviour just because it was wrapped.
        if supports_agent_context is None:
            supports_agent_context = bool(getattr(inner, "supports_agent_context", False))
        self.supports_agent_context = supports_agent_context
        # Framework mode (real training) calls the backend with a gateway
        # session id it never pre-declared; job mode predeclares every run.
        self._lazy_runs = lazy_runs
        self._stats: dict[str, dict[str, int]] = {}

    def __getattr__(self, name: str) -> Any:
        # Forward any other attribute the gateway/verl may read from the client.
        if name.startswith("_"):
            raise AttributeError(name)
        inner = self.__dict__.get("_inner")
        if inner is None:
            raise AttributeError(name)
        return getattr(inner, name)

    def stats(self) -> dict[str, dict[str, int]]:
        return {run_id: dict(entry) for run_id, entry in self._stats.items()}

    def _note(self, run_id: str, complete: bool) -> None:
        entry = self._stats.setdefault(run_id, {"exchanges": 0, "incomplete": 0, "error_responses": 0})
        entry["exchanges"] += 1
        if not complete:
            entry["incomplete"] += 1

    async def generate(
        self,
        request_id: str,
        *,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
        image_data: Any = None,
        video_data: Any = None,
        audio_data: Any = None,
        mm_processor_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> Any:
        request_id_str = str(request_id)
        run_id = request_id_str
        try:
            run_writer = self._writer.run(run_id)
        except KeyError:
            if self._lazy_runs:
                # Real framework mode: map the gateway session id to a stable
                # recording run id and create its run directory lazily.
                from .run_context import session_run_id

                run_id = session_run_id(request_id_str)
                try:
                    run_writer = self._writer.run(run_id)
                except KeyError:
                    from .models import RunMeta, now_iso

                    m = re.match(r"^session-sample-(\d+)-rollout-(\d+)-", request_id_str)
                    notes: dict[str, Any] = {
                        "mode": "framework",
                        "session_id": request_id_str,
                    }
                    if m:
                        notes["sample_index"] = int(m.group(1))
                        notes["rollout_index"] = int(m.group(2))
                    run_writer = self._writer.ensure_run(
                        run_id,
                        RunMeta(
                            run_id=run_id,
                            created_at=now_iso(),
                            task_config={"name": "framework-session"},
                            model_name=self._model_name,
                            notes=notes,
                        ),
                    )
            else:
                # Not a tracked run: forward without recording.
                return await self._inner.generate(
                    request_id=request_id,
                    prompt_ids=prompt_ids,
                    sampling_params=sampling_params,
                    image_data=image_data,
                    video_data=video_data,
                    audio_data=audio_data,
                    mm_processor_kwargs=mm_processor_kwargs,
                    **kwargs,
                )

        request_payload = {
            "request_id": request_id_str,
            "run_id": run_id,
            "prompt_ids": [int(t) for t in prompt_ids],
            "sampling_params": dict(sampling_params),
            "has_image": image_data is not None,
            "has_video": video_data is not None,
        }
        body = canonical_json(request_payload).encode("utf-8")
        summary = gateway_request_summary(prompt_ids, sampling_params, self._tokenizer)
        started = time.time()
        index = await run_writer.next_index()
        record = ExchangeRecord(
            index=index,
            method="POST",
            path=GATEWAY_PATH,
            summary_kind=summary.kind,
            summary=summary.digest,
            request_bytes=len(body),
            request_sha256=sha256_bytes(body),
            request_content_type="application/json",
            response_status=200,
            response_bytes=0,
            response_sha256="",
            response_content_type="application/json",
            response_content_encoding=None,
            started_at=started,
            request_done_at=time.time(),
            upstream_started_at=time.time(),
            upstream_done_at=None,
            complete=False,
        )
        try:
            output = self._inner.generate(
                request_id=request_id,
                prompt_ids=prompt_ids,
                sampling_params=sampling_params,
                image_data=image_data,
                video_data=video_data,
                audio_data=audio_data,
                mm_processor_kwargs=mm_processor_kwargs,
                **kwargs,
            )
            # The real training path may hand us a Ray remote handle: its
            # generate() returns an ObjectRef (awaitable); a local client
            # returns a coroutine.
            if inspect.isawaitable(output):
                output = await output
        except BaseException as exc:
            record.error = f"upstream {type(exc).__name__}: {exc}"
            record.upstream_done_at = time.time()
            await self._commit_incomplete(run_id, run_writer, record, body)
            self._note(run_id, False)
            raise

        record.upstream_done_at = time.time()
        view = output if isinstance(output, TokenOutputView) else _to_view(output)
        record_payload = view.as_dict()
        record_payload["usage"] = {
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": len(view.token_ids),
            "total_tokens": len(prompt_ids) + len(view.token_ids),
        }
        blob = json.dumps(record_payload, ensure_ascii=False).encode("utf-8")
        try:
            part = run_writer.response_part_path(index)
            part.write_bytes(blob)
            run_writer.promote_response(index)
            record.response_bytes = len(blob)
            record.response_sha256 = sha256_bytes(blob)
            record.complete = True
            await run_writer.commit_exchange(record, body)
            with contextlib.suppress(Exception):
                self._writer.flush_manifest()
        except Exception:
            run_writer.mark_poisoned(f"could not persist exchange {record.index}")
            logger.exception("run %s: failed to persist exchange %d", run_id, record.index)
        self._note(run_id, True)
        return output

    async def _commit_incomplete(self, run_id: str, run_writer: Any, record: ExchangeRecord, body: bytes) -> None:
        try:
            await run_writer.commit_exchange(record, body)
            with contextlib.suppress(Exception):
                self._writer.flush_manifest()
        except Exception:
            run_writer.mark_poisoned(f"could not persist exchange {record.index}")
            logger.exception("run %s: failed to persist exchange %d", run_id, record.index)


def _to_view(output: Any) -> TokenOutputView:
    if isinstance(output, TokenOutputView):
        return output
    if isinstance(output, Mapping):
        return TokenOutputView.from_dict(output)
    return TokenOutputView(
        token_ids=[int(t) for t in getattr(output, "token_ids", [])],
        log_probs=getattr(output, "log_probs", None),
        stop_reason=getattr(output, "stop_reason", None),
        num_preempted=getattr(output, "num_preempted", None),
        extra_fields=dict(getattr(output, "extra_fields", None) or {}),
    )


# ---------------------------------------------------------------------------
# ReplayLLMClient: serves recorded TokenOutputs without a model
# ---------------------------------------------------------------------------
class ReplayLLMClient:
    """LLMServerClient-compatible backend that replays recorded generations.

    ``run_map`` maps each gateway session id (replay run id) to the recorded
    run id it replays, giving every replica its own match state.
    """

    def __init__(
        self,
        recording: Recording,
        *,
        run_map: Mapping[str, str],
        tokenizer: Any = None,
        pacing: bool = False,
        pacing_max_s: float = 0.0,
        replay_errors: bool = False,
    ) -> None:
        self._recording = recording
        self._run_map = dict(run_map)
        self._recording_run_ids = set(recording.run_ids())
        self._tokenizer = tokenizer
        self._states: dict[str, ReplayRunState] = {}
        self._totals: dict[str, int] = {}
        for replay_id, recorded_id in self._run_map.items():
            # High-fidelity replay keeps superseded retry attempts too: the
            # agent must see the same failures (and retry them) as on record.
            state = ReplayRunState(
                replay_id,
                [e.record for e in recording.exchanges(recorded_id)],
                skip_retry=not replay_errors,
            )
            self._states[replay_id] = state
            self._totals[replay_id] = state.total
        self._miss_counts: dict[str, int] = {}
        self._miss_examples: dict[str, list[dict[str, Any]]] = {}
        self._timeline: dict[str, list[dict[str, Any]]] = {}
        self._pacing = pacing
        self._pacing_max_s = pacing_max_s
        self._replay_errors = replay_errors
        self.supports_agent_context = False
        # Wall-clock pacing (optional): align the replay with the recorded
        # request timeline (relative to each run's first model call) instead of
        # sleeping the recorded service time per call; preserves inter-request
        # gaps, retry back-off and retry timing.
        self._pace_wall = False
        self._pace_offset_s = 0.0
        self._pace_anchor: dict[
            str, tuple[float, float]
        ] = {}  # replay_id -> (replay_first_arrival, rec_first_started_at)
        self._rec_first_started: dict[str, float] = {}
        for replay_id, recorded_id in self._run_map.items():
            exchanges = recording.exchanges(recorded_id)
            starts = [e.record.started_at for e in exchanges if isinstance(e.record.started_at, int | float)]
            if starts:
                self._rec_first_started[replay_id] = min(starts)

    def enable_wall_pacing(self, *, offset_s: float = 0.0) -> None:
        """Serve each response at ``recorded.started_at + offset_s`` (wall-clock pacing).

        Unlike per-call service-time pacing this also reproduces retry gaps / DSH
        back-off timing from the recording, so the replay timeline matches the
        recording one-to-one.
        """
        self._pace_wall = True
        self._pace_offset_s = float(offset_s)

    def stats(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for replay_id in self._run_map:
            state = self._states.get(replay_id)
            total = self._totals[replay_id]
            matched = state.consumed_count if state is not None else 0
            out[replay_id] = {
                "total": total,
                "matched": matched,
                "remaining": total - matched,
                "misses": self._miss_counts.get(replay_id, 0),
                "skipped_retries": state.skipped_retries if state is not None else 0,
                "miss_examples": list(self._miss_examples.get(replay_id, [])),
            }
        return out

    def timing(self) -> dict[str, list[dict[str, Any]]]:
        out: dict[str, list[dict[str, Any]]] = {}
        for run_id, rows in self._timeline.items():
            out[run_id] = [dict(r) for r in sorted(rows, key=lambda r: r["started_at"])]
        return out

    def _resolve_replay_id(self, request_id: str) -> tuple[str, str] | None:
        """Map a replay request id (possibly a framework uuid session id) to its state."""
        if request_id in self._run_map:
            return request_id, self._run_map[request_id]
        from .run_context import session_run_id

        normalized = session_run_id(request_id)
        recorded_id = self._run_map.get(normalized)
        if recorded_id is not None:
            return normalized, recorded_id
        return None

    def _record_miss(self, replay_id: str, message: str, summary: RequestSummary) -> None:
        self._miss_counts[replay_id] = self._miss_counts.get(replay_id, 0) + 1
        examples = self._miss_examples.setdefault(replay_id, [])
        if len(examples) < 20:
            examples.append({"kind": summary.kind, "digest": summary.digest[:16], "message": message})

    async def generate(
        self,
        request_id: str,
        *,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
        image_data: Any = None,
        video_data: Any = None,
        audio_data: Any = None,
        mm_processor_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> TokenOutputView:
        resolved = self._resolve_replay_id(str(request_id))
        if resolved is None:
            raise RuntimeError(f"replay: unknown gateway session {request_id!r}")
        replay_id, recorded_id = resolved
        state = self._states.get(replay_id)
        if state is None or recorded_id not in self._recording_run_ids:
            raise RuntimeError(f"replay: unknown gateway session {request_id!r}")
        arrived = time.time()
        summary = gateway_request_summary(prompt_ids, sampling_params, self._tokenizer)
        try:
            record = state.match(summary)
        except ReplayMiss as exc:
            self._record_miss(replay_id, str(exc), summary)
            raise RuntimeError(f"replay miss: {exc}") from exc

        pause_ms = 0.0
        if self._pace_wall:
            # Wall-clock pacing: align this run's request timeline to the
            # recording's, anchored at the first model call of the run.
            rec_first = self._rec_first_started.get(replay_id)
            if rec_first is not None and isinstance(record.started_at, int | float):
                anchor = self._pace_anchor.get(replay_id)
                if anchor is None:
                    anchor = (arrived, rec_first)
                    self._pace_anchor[replay_id] = anchor
                target = anchor[0] + (record.started_at - anchor[1]) + self._pace_offset_s
                delay = target - arrived
                if delay > 0:
                    t0 = time.monotonic()
                    await asyncio.sleep(delay)
                    pause_ms = round((time.monotonic() - t0) * 1000.0, 2)
        elif self._pacing and record.upstream_done_at is not None and record.started_at is not None:
            # High-fidelity default: pacing_max_s <= 0 means "no cap" (use the
            # recorded upstream service time verbatim).
            delay = max(0.0, record.upstream_done_at - record.started_at)
            if self._pacing_max_s and self._pacing_max_s > 0:
                delay = min(delay, self._pacing_max_s)
            if delay > 0:
                t0 = time.monotonic()
                await asyncio.sleep(delay)
                pause_ms = round((time.monotonic() - t0) * 1000.0, 2)

        if not record.complete:
            # Faithful failure replay: reproduce the recorded upstream error
            # (e.g. TimeoutError / ServerDisconnectedError) at the recorded
            # moment so the agent goes through the same retry path.
            recorded_model_ms = None
            if record.upstream_done_at is not None and record.started_at is not None:
                recorded_model_ms = round((record.upstream_done_at - record.started_at) * 1000.0, 2)
            served_at = time.time()
            self._timeline.setdefault(replay_id, []).append(
                {
                    "index": record.index,
                    "started_at": arrived,
                    "served_at": served_at,
                    "served_ms": round((served_at - arrived) * 1000.0 - pause_ms, 2),
                    "recorded_model_ms": recorded_model_ms,
                    "pacing_pause_ms": pause_ms,
                    "status": record.response_status,
                    "response_bytes": 0,
                    "error": record.error,
                }
            )
            if self._replay_errors:
                raise _replay_error(record.error)
            raise RuntimeError(f"replay: exchange {record.index} is incomplete ({record.error})")

        blob = self._recording.read_response(recorded_id, record.index)
        if len(blob) != record.response_bytes or (
            not self._recording.verified and sha256_bytes(blob) != record.response_sha256
        ):
            raise RuntimeError(f"replay: response blob of exchange {record.index} failed the integrity check")
        data = json.loads(blob.decode("utf-8"))
        served = time.time()
        recorded_model_ms = None
        if record.upstream_done_at is not None and record.started_at is not None:
            recorded_model_ms = round((record.upstream_done_at - record.started_at) * 1000.0, 2)
        self._timeline.setdefault(replay_id, []).append(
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
        return TokenOutputView.from_dict(data)


_ERROR_TYPES: dict[str, type[BaseException]] = {
    "TimeoutError": TimeoutError,
    "ConnectionError": ConnectionError,
    "OSError": OSError,
}


def _replay_error(recorded_error: str | None) -> BaseException:
    """Rebuild the exception recorded at the boundary (``upstream <Type>: <msg>``)."""
    text = (recorded_error or "").strip()
    if text.startswith("upstream "):
        text = text[len("upstream ") :]
    name, _, message = text.partition(": ")
    cls = _ERROR_TYPES.get(name, RuntimeError)
    return cls(message or name or "incomplete exchange")


# ---------------------------------------------------------------------------
# HttpCompletionsLLMServerClient: LLMServerClient over a vLLM /v1/completions
# ---------------------------------------------------------------------------
def completions_url(upstream_base: str) -> str:
    base = upstream_base.rstrip("/")
    if base.endswith("/chat/completions"):
        return base[: -len("/chat/completions")] + "/completions"
    if base.endswith("/v1"):
        return base + "/completions"
    return base + "/v1/completions"


class HttpCompletionsLLMServerClient:
    """Stand-in LLMServerClient that posts token ids to an OpenAI-compatible vLLM.

    Mirrors the ``generate`` contract of ``verl.workers.rollout.llm_server.LLMServerClient``
    for standalone runs (no Ray replica pool): ``prompt_ids`` go straight to
    ``/v1/completions`` with ``return_token_ids=true`` and the response's
    ``token_ids`` become the ``TokenOutput``.
    """

    def __init__(
        self,
        upstream_base: str,
        model: str,
        *,
        api_key: str | None = None,
        timeout: float = 900.0,
    ) -> None:
        self.url = completions_url(upstream_base)
        self.model = model
        self.api_key = api_key
        self.timeout = timeout
        self._session: Any = None

    async def _client(self) -> Any:
        import aiohttp

        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=self.timeout))
        return self._session

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None

    async def generate(
        self,
        request_id: str,
        *,
        prompt_ids: list[int],
        sampling_params: dict[str, Any],
        image_data: Any = None,
        video_data: Any = None,
        audio_data: Any = None,
        mm_processor_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> TokenOutputView:
        if image_data or video_data or audio_data:
            raise NotImplementedError("multimodal inputs need the verl LLMServerClient backend")
        body: dict[str, Any] = {
            "model": self.model,
            "prompt": [int(t) for t in prompt_ids],
            "max_tokens": int(sampling_params.get("max_tokens") or 1024),
            "temperature": float(sampling_params.get("temperature", 0.0)),
            "return_token_ids": True,
        }
        if sampling_params.get("top_p") is not None:
            body["top_p"] = sampling_params["top_p"]
        if sampling_params.get("top_k") is not None:
            body["top_k"] = sampling_params["top_k"]
        if sampling_params.get("stop"):
            body["stop"] = sampling_params["stop"]
        want_logprobs = bool(sampling_params.get("logprobs"))
        if want_logprobs:
            body["logprobs"] = 1
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        client = await self._client()
        async with client.post(self.url, json=body, headers=headers) as resp:
            text = await resp.text()
            if resp.status != 200:
                raise RuntimeError(f"vLLM {self.url} HTTP {resp.status}: {text[:500]}")
            data = json.loads(text)
        choice = (data.get("choices") or [{}])[0]
        token_ids = choice.get("token_ids")
        if not token_ids:
            raise RuntimeError("vLLM response has no token_ids (does the server support return_token_ids?)")
        log_probs = None
        if want_logprobs:
            token_logprobs = (choice.get("logprobs") or {}).get("token_logprobs")
            if token_logprobs is not None and len(token_logprobs) == len(token_ids):
                log_probs = [float(x) if x is not None else 0.0 for x in token_logprobs]
        finish = choice.get("finish_reason")
        stop_reason = {"stop": "completed", "length": "length"}.get(finish, finish)
        return TokenOutputView(
            token_ids=[int(t) for t in token_ids],
            log_probs=log_probs,
            stop_reason=stop_reason,
            extra_fields={},
        )


# ---------------------------------------------------------------------------
# Real uni-agent GatewayActor glue (non-invasive; imported lazily)
# ---------------------------------------------------------------------------
def build_gateway_actor_config(
    tokenizer: Any,
    *,
    tool_parser_name: str | None = "deepseek_v4",
    hf_model_type: str | None = "deepseek_v4",
    allowed_sampling_keys: Iterable[str] | None = None,
    apply_chat_template_kwargs: Mapping[str, Any] | None = None,
) -> Any:
    """Build the real ``GatewayActorConfig`` for a token-level gateway run."""
    from uni_agent.gateway.config import GatewayActorConfig

    return GatewayActorConfig(
        tokenizer=tokenizer,
        tool_parser_name=tool_parser_name,
        rollout_backend=None,  # None -> verl tool-parser registry (e.g. deepseek_v4)
        hf_model_type=hf_model_type,
        apply_chat_template_kwargs=dict(apply_chat_template_kwargs or {}),
        allowed_request_sampling_param_keys=frozenset(allowed_sampling_keys or DEFAULT_ALLOWED_SAMPLING_KEYS),
    )


def create_gateway_actor(config: Any, backend: Any) -> Any:
    """Instantiate uni-agent's real ``_GatewayActor`` with an injected backend."""
    from uni_agent.gateway.gateway import _GatewayActor

    return _GatewayActor(config, backend)


def _gateway_bind(bind_address: str | None) -> None:
    if bind_address:
        os.environ["UNI_AGENT_GATEWAY_BIND_ADDRESS"] = bind_address


@dataclass
class GatewayRunSpec:
    """One episode: a model-free task config plus run identity."""

    run_id: str
    task_config: dict[str, Any]
    model_name: str | None = None
    timeout_s: float | None = None
    task_config_path: str | None = None


def _spec_proxy_ports(specs: Sequence[GatewayRunSpec]) -> list[int]:
    """AgentEnv proxy_port values declared by task configs (gateway reverse tunnel)."""
    ports: set[int] = set()
    for spec in specs:
        sandbox = spec.task_config.get("sandbox") if isinstance(spec.task_config, dict) else None
        kwargs = sandbox.get("sandbox_kwargs") if isinstance(sandbox, dict) else None
        port = kwargs.get("proxy_port") if isinstance(kwargs, dict) else None
        if isinstance(port, int) and not isinstance(port, bool) and 2 <= port <= 65535:
            ports.add(port)
    return sorted(ports)


async def _start_proxy_port_forwarders(
    actor: Any, specs: Sequence[GatewayRunSpec], bind_address: str | None
) -> list[Any]:
    """Expose the actor's ephemeral port on the task's proxy_port when configured.

    The real framework's task_runner rewrites ``agent.model.base_url`` to
    ``http://<gateway-host>:<proxy_port>/sessions/<id>/v1`` for AgentEnv tasks
    declaring ``sandbox_kwargs.proxy_port``.  The actual gateway actor binds an
    ephemeral port, so we forward proxy_port -> actor port locally.
    """
    ports = _spec_proxy_ports(specs)
    actor_port = getattr(actor, "_server_port", None)
    if not ports or not actor_port:
        return []
    host = bind_address or getattr(actor, "_server_address", None) or "0.0.0.0"
    target_host = getattr(actor, "_server_address", None) or "127.0.0.1"
    if target_host in ("0.0.0.0", "::"):
        target_host = "127.0.0.1"
    servers: list[Any] = []

    async def _proxy(local_reader: asyncio.StreamReader, local_writer: asyncio.StreamWriter) -> None:
        try:
            remote_reader, remote_writer = await asyncio.open_connection(target_host, actor_port)
        except Exception:
            local_writer.close()
            return

        async def _pipe(src: asyncio.StreamReader, dst: asyncio.StreamWriter) -> None:
            try:
                while True:
                    data = await src.read(65536)
                    if not data:
                        break
                    dst.write(data)
                    await dst.drain()
            except Exception:
                pass
            finally:
                with contextlib.suppress(Exception):
                    dst.close()

        await asyncio.gather(_pipe(local_reader, remote_writer), _pipe(remote_reader, local_writer))

    for port in ports:
        try:
            server = await asyncio.start_server(_proxy, host=host, port=port)
            servers.append(server)
            logger.info("proxy_port %s: forwarding to gateway %s:%s", port, target_host, actor_port)
        except OSError as exc:
            logger.warning("proxy_port %s could not be bound on %s: %s", port, host, exc)
    return servers


async def _stop_proxy_port_forwarders(servers: Sequence[Any]) -> None:
    for server in servers:
        with contextlib.suppress(Exception):
            server.close()
    for server in servers:
        with contextlib.suppress(Exception):
            await server.wait_closed()


def _agent_name(task_config: Mapping[str, Any]) -> str | None:
    agent = task_config.get("agent")
    if isinstance(agent, Mapping) and isinstance(agent.get("name"), str):
        return agent["name"]
    return None


SANDBOX_TAG_KEY = "uni_replay_tag"
SANDBOX_RUN_KEY = "uni_replay_run"


def with_sandbox_metadata(task_config: Mapping[str, Any], *, tag: str | None, run_id: str) -> dict[str, Any]:
    """Return a task config copy whose AgentEnv sandbox carries owner metadata.

    The AgentEnv control plane echoes ``metadata`` in its inventory
    (``GET /sandboxes``), so the collector can restrict sandbox counts / guest
    metrics to the sandboxes launched by this recording or replay, even when
    other teams share the same host.
    """
    cfg = json.loads(json.dumps(task_config, default=str))
    if not tag:
        return cfg
    sandbox = cfg.get("sandbox")
    if not isinstance(sandbox, dict):
        return cfg
    kwargs = sandbox.get("sandbox_kwargs")
    if not isinstance(kwargs, dict):
        kwargs = {}
        sandbox["sandbox_kwargs"] = kwargs
    metadata = kwargs.get("metadata")
    metadata = dict(metadata) if isinstance(metadata, dict) else {}
    metadata[SANDBOX_TAG_KEY] = tag
    metadata[SANDBOX_RUN_KEY] = run_id
    kwargs["metadata"] = metadata
    return cfg


def session_replay_id(recorded_id: str, replica: int, replicas: int) -> str:
    """Replay session id for one replica of a recorded run (1:1 keeps the id)."""
    return recorded_id if replicas == 1 else f"{recorded_id}-r{replica}"


_EVAL_META_KEYS = (
    "instance_id",
    "repo",
    "base_commit",
    "test_patch",
    "test_cmd",
    "FAIL_TO_PASS",
    "PASS_TO_PASS",
)

_DEFAULT_POOL_PATHS = (
    "/xc_work/instances_pool.json",
    "/home/xc/xc_work/instances_pool.json",
    "/home/xc/simplified-traj-record-replay/instances_pool.json",
)


def _load_instance_pool(pool_path: str | os.PathLike[str] | None) -> dict[str, dict[str, Any]]:
    """Index the SWE-rebench instance pool by template name and run_id."""
    path_candidates = [Path(pool_path)] if pool_path else [Path(p) for p in _DEFAULT_POOL_PATHS]
    for path in path_candidates:
        try:
            if not path.is_file():
                continue
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        index: dict[str, dict[str, Any]] = {}
        if isinstance(raw, list):
            for item in raw:
                if not isinstance(item, dict):
                    continue
                for key in (item.get("template"), item.get("run_id"), item.get("instance_id")):
                    if isinstance(key, str) and key:
                        index.setdefault(key, item)
        return index
    return {}


def with_replay_eval(
    task_config: Mapping[str, Any], *, pool: Mapping[str, dict[str, Any]] | None = None
) -> dict[str, Any]:
    """Return a task config that computes the reward after replaying the agent.

    * ``gw_swe_task`` (agent only) -> ``gw_swe_eval_task`` (agent + reward).
    * Missing eval metadata (test_patch/base_commit/FAIL_TO_PASS/PASS_TO_PASS)
      is backfilled from the SWE-rebench pool by sandbox template, so
      recordings that only carried the agent prompt can still be evaluated.
    """
    cfg = json.loads(json.dumps(task_config, default=str))
    meta = dict(cfg.get("metadata") or {}) if isinstance(cfg.get("metadata"), dict) else {}
    if not meta.get("test_patch"):
        sandbox = cfg.get("sandbox") or {}
        kwargs = sandbox.get("sandbox_kwargs") if isinstance(sandbox, dict) else {}
        template = kwargs.get("template") if isinstance(kwargs, dict) else None
        item = pool.get(template) if (pool and isinstance(template, str)) else None
        if isinstance(item, dict):
            for key in _EVAL_META_KEYS:
                if item.get(key) is not None and meta.get(key) is None:
                    meta[key] = item[key]
    if all(meta.get(k) for k in ("test_patch", "base_commit")) and (
        meta.get("FAIL_TO_PASS") or meta.get("PASS_TO_PASS")
    ):
        cfg["name"] = "gw_swe_eval_task"
        cfg["metadata"] = meta
        cfg.setdefault("eval_timeout", 600.0)
        cfg.setdefault("save_dsh_sessions", True)
    return cfg


async def _run_gateway_spec(
    actor: Any,
    spec: GatewayRunSpec,
    *,
    session_sampling_params: dict[str, Any] | None,
    log_root: Path | None,
    default_model_name: str | None,
) -> RunOutcome:
    """Run one task through uni-agent's real task_runner against a gateway session."""
    from uni_agent.framework import task_runner as uni_task_runner
    from uni_agent.logging import sample_logging

    log_path: str | None = None
    if log_root is not None:
        run_dir = Path(log_root) / spec.run_id
        run_dir.mkdir(parents=True, exist_ok=True)
        log_path = str(run_dir / "task.log")

    started = time.time()
    result = None
    error: str | None = None
    finalized = 0
    run_task_ended: float | None = None
    try:
        async with sample_logging(spec.run_id, log_path):
            handle = await actor.create_session(spec.run_id, sampling_params=dict(session_sampling_params or {}))
            task_cfg = dict(spec.task_config)
            if log_root is not None:
                # Tell the task (gw_tasks) where to drop the DSH session trace copy.
                # Recorded in run.json; replay ignores unknown fields at load, and
                # the value is only a destination path for telemetry.
                task_cfg["dsh_sessions_dir"] = str(Path(log_root) / spec.run_id / "dsh_sessions")
            try:
                coro = uni_task_runner.run_task(
                    session=handle,
                    tools_kwargs={"task": task_cfg},
                    raw_prompt=spec.task_config.get("prompt"),
                    sample_index=None,
                    task_config_path=spec.task_config_path,
                    api_key="EMPTY",
                    model_name=spec.model_name or default_model_name,
                )
                if spec.timeout_s is None:
                    result = await coro
                else:
                    result = await asyncio.wait_for(coro, timeout=spec.timeout_s)
            except BaseException:
                try:
                    await asyncio.shield(actor.abort_session(spec.run_id))
                except Exception:
                    logger.warning("session %s: abort failed", spec.run_id, exc_info=True)
                raise
            run_task_ended = time.time()
            trajectories = await actor.finalize_session(spec.run_id)
            finalized = len(trajectories)
    except asyncio.TimeoutError:
        error = f"run exceeded the timeout of {spec.timeout_s}s"
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        logger.exception("gateway run %s failed", spec.run_id)
    ended = time.time()
    # Telemetry split (all wall clock, time.time()):
    #   agent_wall_s = run started -> run_task returned (armed agent finished; no finalize)
    #   finalize_s   = run_task returned -> finalize_session done (gateway session finalize)
    #   wall_s       = run started -> run ended (total; equals outcome.wall_s)
    agent_wall = (run_task_ended - started) if run_task_ended is not None else (ended - started)
    finalize_s = (ended - run_task_ended) if run_task_ended is not None else 0.0
    return RunOutcome(
        run_id=spec.run_id,
        reward=result.reward if result is not None else None,
        accuracy=result.accuracy if result is not None else None,
        finished=result.finished if result is not None else None,
        extra_info=json.loads(json.dumps(result.extra_info, default=str)) if result is not None else {},
        error=error,
        started_at=started,
        ended_at=ended,
        wall_s=ended - started,
        log_path=log_path,
        complete=error is None,
        boundary_stats={
            "trajectories": finalized,
            "agent_wall_s": round(agent_wall, 3),
            "finalize_s": round(finalize_s, 3),
        },
    )


def _gateway_stats_outcomes(
    writer: RecordingWriter, specs: Sequence[GatewayRunSpec], outcomes: Sequence[RunOutcome], stats: dict[str, Any]
) -> None:
    for spec, outcome in zip(specs, outcomes, strict=True):
        entry = dict(stats.get(spec.run_id, {}))
        outcome.exchange_count = int(entry.get("matched", entry.get("exchanges", 0)))
        if "trajectories" in (outcome.boundary_stats or {}):
            entry.setdefault("trajectories", outcome.boundary_stats["trajectories"])
        outcome.boundary_stats = entry
        with contextlib.suppress(KeyError):
            writer.run(spec.run_id).write_outcome(outcome)


async def record_runs_gateway(
    specs: Iterable[GatewayRunSpec],
    *,
    writer: RecordingWriter,
    upstream_base: str,
    model_name: str,
    tokenizer_path: str | os.PathLike[str] | None = None,
    tool_parser_name: str | None = "deepseek_v4",
    hf_model_type: str | None = "deepseek_v4",
    allowed_sampling_keys: Iterable[str] | None = None,
    apply_chat_template_kwargs: Mapping[str, Any] | None = None,
    bind_address: str | None = None,
    log_root: Path | None = None,
    concurrency: int = 1,
    upstream_timeout: float = 900.0,
    session_sampling_params: Mapping[str, Any] | None = None,
    run_notes: Mapping[str, Any] | None = None,
    sandbox_tag: str | None = None,
    task_config_path: str | None = None,
) -> list[RunOutcome]:
    """Run specs through the real GatewayActor, recording at gateway<->llmserver."""
    _gateway_bind(bind_address)
    tokenizer = load_tokenizer(tokenizer_path)
    if tokenizer is None:
        raise ValueError("gateway record needs --tokenizer (tokenizer.json for the served model)")
    config = build_gateway_actor_config(
        tokenizer,
        tool_parser_name=tool_parser_name,
        hf_model_type=hf_model_type,
        allowed_sampling_keys=allowed_sampling_keys,
        apply_chat_template_kwargs=apply_chat_template_kwargs,
    )
    inner = HttpCompletionsLLMServerClient(upstream_base, model_name, timeout=upstream_timeout)
    backend = RecordingLLMClient(inner, writer, tokenizer=tokenizer, model_name=model_name)
    actor = create_gateway_actor(config, backend)
    await actor.start()
    specs = list(specs)
    forwarders = await _start_proxy_port_forwarders(actor, specs, bind_address)
    notes = dict(run_notes or {})
    if task_config_path:
        notes["task_config_path"] = str(task_config_path)
    semaphore = asyncio.Semaphore(max(1, concurrency))

    async def _run_one(spec: GatewayRunSpec) -> RunOutcome:
        async with semaphore:
            writer.begin_run(
                RunMeta(
                    run_id=spec.run_id,
                    created_at=now_iso(),
                    task_config=spec.task_config,
                    model_name=spec.model_name or model_name,
                    agent_name=_agent_name(spec.task_config),
                    notes=notes,
                )
            )
            run_spec = GatewayRunSpec(
                run_id=spec.run_id,
                task_config=with_sandbox_metadata(spec.task_config, tag=sandbox_tag, run_id=spec.run_id),
                model_name=spec.model_name,
                timeout_s=spec.timeout_s,
                task_config_path=spec.task_config_path or task_config_path,
            )
            return await _run_gateway_spec(
                actor,
                run_spec,
                session_sampling_params=dict(session_sampling_params or {"temperature": 0.0, "max_tokens": 8192}),
                log_root=log_root,
                default_model_name=model_name,
            )

    try:
        outcomes = list(await asyncio.gather(*(_run_one(spec) for spec in specs)))
    finally:
        await _stop_proxy_port_forwarders(forwarders)
        with contextlib.suppress(Exception):
            await actor.shutdown()
        with contextlib.suppress(Exception):
            await inner.close()
    _gateway_stats_outcomes(writer, specs, outcomes, backend.stats())
    return outcomes


def build_gateway_replay_run_map(selected: Sequence[str], replicas: int) -> dict[str, str]:
    if replicas < 1:
        raise ValueError("replicas must be at least 1")
    run_map: dict[str, str] = {}
    for recorded_id in selected:
        for k in range(1, replicas + 1):
            replay_id = session_replay_id(recorded_id, k, replicas)
            if replay_id in run_map:
                raise ValueError(f"duplicate replay run id {replay_id!r}")
            run_map[replay_id] = recorded_id
    return run_map


async def replay_runs_gateway(
    recording: Recording,
    *,
    run_ids: Iterable[str] | None = None,
    replicas: int = 1,
    tokenizer_path: str | os.PathLike[str] | None = None,
    tool_parser_name: str | None = "deepseek_v4",
    hf_model_type: str | None = "deepseek_v4",
    allowed_sampling_keys: Iterable[str] | None = None,
    apply_chat_template_kwargs: Mapping[str, Any] | None = None,
    bind_address: str | None = None,
    log_root: Path | None = None,
    concurrency: int = 1,
    timeout_s: float | None = None,
    pacing: bool = False,
    pacing_max_s: float = 0.0,
    replay_errors: bool = False,
    pace_wall: bool = False,
    replay_eval: bool = True,
    pool_path: str | os.PathLike[str] | None = None,
    session_sampling_params: Mapping[str, Any] | None = None,
    sandbox_tag: str | None = None,
    task_config_path: str | None = None,
) -> tuple[list[RunOutcome], dict[str, str]]:
    """Replay recorded runs through the real GatewayActor with no model at all.

    ``replay_eval`` (default on) re-runs the reward evaluation inside the replay
    sandbox after the agent finishes: recorded ``gw_swe_task`` runs (agent only)
    are promoted to ``gw_swe_eval_task`` and their eval metadata is backfilled
    from the SWE-rebench instance pool when the recording did not carry it.
    """
    selected = list(run_ids) if run_ids is not None else recording.run_ids()
    unknown = [run_id for run_id in selected if run_id not in recording.run_ids()]
    if unknown:
        raise ValueError(f"unknown recorded run id(s) {unknown}; available: {recording.run_ids()}")
    run_map = build_gateway_replay_run_map(selected, replicas)
    pool = _load_instance_pool(pool_path) if replay_eval else {}
    specs: list[GatewayRunSpec] = []
    for replay_id, recorded_id in run_map.items():
        meta = recording.run_meta(recorded_id)
        task_cfg = meta.task_config
        if replay_eval:
            task_cfg = with_replay_eval(task_cfg, pool=pool)
        run_task_config_path = task_config_path or (meta.notes or {}).get("task_config_path")
        specs.append(
            GatewayRunSpec(
                run_id=replay_id,
                task_config=with_sandbox_metadata(task_cfg, tag=sandbox_tag, run_id=replay_id),
                model_name=meta.model_name,
                timeout_s=timeout_s,
                task_config_path=run_task_config_path,
            )
        )
    if not specs:
        raise ValueError("no runs selected for replay")

    _gateway_bind(bind_address)
    tokenizer = load_tokenizer(tokenizer_path)
    if tokenizer is None:
        raise ValueError("gateway replay needs --tokenizer (tokenizer.json for the served model)")
    config = build_gateway_actor_config(
        tokenizer,
        tool_parser_name=tool_parser_name,
        hf_model_type=hf_model_type,
        allowed_sampling_keys=allowed_sampling_keys,
        apply_chat_template_kwargs=apply_chat_template_kwargs,
    )
    backend = ReplayLLMClient(
        recording,
        run_map=run_map,
        tokenizer=tokenizer,
        pacing=pacing,
        pacing_max_s=pacing_max_s,
        replay_errors=replay_errors,
    )
    if pace_wall:
        backend.enable_wall_pacing()
    actor = create_gateway_actor(config, backend)
    await actor.start()
    forwarders = await _start_proxy_port_forwarders(actor, specs, bind_address)
    semaphore = asyncio.Semaphore(max(1, concurrency))

    async def _run_one(spec: GatewayRunSpec) -> RunOutcome:
        async with semaphore:
            outcome = await _run_gateway_spec(
                actor,
                spec,
                session_sampling_params=dict(session_sampling_params or {"temperature": 0.0, "max_tokens": 8192}),
                log_root=log_root,
                default_model_name=spec.model_name,
            )
            return outcome

    try:
        outcomes = list(await asyncio.gather(*(_run_one(spec) for spec in specs)))
        timing = backend.timing()
        for outcome in outcomes:
            outcome.timeline = timing.get(outcome.run_id, [])
    finally:
        await _stop_proxy_port_forwarders(forwarders)
        with contextlib.suppress(Exception):
            await actor.shutdown()
    for spec, outcome in zip(specs, outcomes, strict=True):
        entry = dict(backend.stats().get(spec.run_id, {}))
        entry.setdefault("trajectories", (outcome.boundary_stats or {}).get("trajectories", 0))
        outcome.exchange_count = int(entry.get("matched", 0))
        outcome.boundary_stats = entry
    return outcomes, run_map
