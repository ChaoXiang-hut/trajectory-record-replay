"""Trajectory-derived timing metrics from recordings, replays and DSH traces.

The host sampler (``sampler.py``) answers "how busy is the machine"; this module
answers "how did the agent's execution behave": per-turn model latency, TTFT,
inter-turn gap (tool + agent time, the signal oversubscription degrades first),
token usage, tool call names, and - when DSH ``session.jsonl`` files were
collected from the sandbox - per-tool and per-step durations.

Two data sources, both optional:

* ``exchanges.jsonl`` + ``blobs/`` inside a recording run directory (works for
  every agent, no sandbox access needed). Inter-turn gap is derived as
  ``next.started_at - prev.upstream_done_at``.
* DSH plaintext session logs (``.../session.jsonl``): ``tool/call``,
  ``tool/result``, ``step/start``, ``step/end``, ``assistant/message`` events.

Pure functions take parsed dicts/bytes so they are fixture-testable.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _pct(values: list[float], p: float) -> float | None:
    vals = sorted(float(v) for v in values if isinstance(v, (int, float)))
    if not vals:
        return None
    idx = min(len(vals) - 1, max(0, int(round((len(vals) - 1) * p))))
    return round(vals[idx], 2)


def _mean(values: list[float]) -> float | None:
    vals = [float(v) for v in values if isinstance(v, (int, float))]
    return round(sum(vals) / len(vals), 2) if vals else None


def _ms(seconds: float | None) -> float | None:
    return round(seconds * 1000.0, 2) if isinstance(seconds, (int, float)) else None


def dist(values: list[float]) -> dict[str, Any]:
    """Common latency distribution block (milliseconds)."""
    vals = [float(v) for v in values if isinstance(v, (int, float))]
    return {
        "n": len(vals),
        "total": round(sum(vals), 2) if vals else 0.0,
        "mean": _mean(vals),
        "p50": _pct(vals, 0.5),
        "p95": _pct(vals, 0.95),
        "p99": _pct(vals, 0.99),
        "max": round(max(vals), 2) if vals else None,
    }


# ---------------------------------------------------------------------------
# response body decoding: tokens, tool calls, finish reason
# ---------------------------------------------------------------------------
def decode_response_usage(blob: bytes) -> dict[str, Any] | None:
    """Extract the ``usage`` block from an SSE stream or a JSON completion."""
    raw = blob.decode("utf-8", errors="replace") if isinstance(blob, (bytes, bytearray)) else str(blob)
    usage: dict[str, Any] | None = None
    if raw.lstrip().startswith("data:") or "data:" in raw[:256]:
        for line in raw.splitlines():
            line = line.strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if not payload or payload == "[DONE]":
                continue
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and obj.get("usage"):
                usage = obj["usage"]
    else:
        try:
            obj = json.loads(raw)
            if isinstance(obj, dict) and obj.get("usage"):
                usage = obj["usage"]
        except json.JSONDecodeError:
            usage = None
    if not isinstance(usage, dict):
        return None
    prompt_details = usage.get("prompt_tokens_details") or {}
    completion_details = usage.get("completion_tokens_details") or {}
    return {
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "total_tokens": usage.get("total_tokens"),
        "cached_tokens": prompt_details.get("cached_tokens"),
        "reasoning_tokens": completion_details.get("reasoning_tokens"),
    }


def decode_response_tool_calls(blob: bytes) -> dict[str, Any]:
    """Tool call names + finish reason from an SSE stream or JSON completion."""
    raw = blob.decode("utf-8", errors="replace") if isinstance(blob, (bytes, bytearray)) else str(blob)
    names: dict[int, str] = {}
    finish_reason = None
    assistant_messages = 0
    if raw.lstrip().startswith("data:") or "data:" in raw[:256]:
        for line in raw.splitlines():
            line = line.strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if not payload or payload == "[DONE]":
                continue
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            for choice in obj.get("choices") or []:
                if not isinstance(choice, dict):
                    continue
                delta = choice.get("delta") or {}
                if not isinstance(delta, dict):
                    continue
                if delta.get("role") == "assistant" or delta.get("content") or delta.get("tool_calls"):
                    assistant_messages = 1
                for call in delta.get("tool_calls") or []:
                    if not isinstance(call, dict):
                        continue
                    idx = call.get("index", 0)
                    fn = call.get("function") or {}
                    if fn.get("name") and idx not in names:
                        names[idx] = fn["name"]
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
    else:
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            obj = None
        if isinstance(obj, dict):
            for choice in obj.get("choices") or []:
                msg = (choice or {}).get("message") or {}
                if msg:
                    assistant_messages = 1
                for i, call in enumerate(msg.get("tool_calls") or []):
                    fn = (call or {}).get("function") or {}
                    if fn.get("name"):
                        names[i] = fn["name"]
                if choice.get("finish_reason"):
                    finish_reason = choice["finish_reason"]
    return {
        "tool_calls": [names[k] for k in sorted(names)],
        "finish_reason": finish_reason,
        "assistant_message": assistant_messages,
    }


# ---------------------------------------------------------------------------
# exchange-based trajectory timing (works for any agent)
# ---------------------------------------------------------------------------
def summarize_exchange_records(
    records: list[dict[str, Any]],
    *,
    read_blob=None,
) -> dict[str, Any]:
    """Derive per-turn latencies, TTFT and inter-turn gaps from ExchangeRecords.

    ``records`` are the ``ExchangeRecord.as_dict()`` (or JSONL) dicts of one run
    in arrival order. ``read_blob(index)`` may return the stored response bytes
    for that exchange (used for tokens / tool-call names); when omitted only
    timing fields are used.
    """
    rows = sorted(records, key=lambda r: (r.get("index", 0), r.get("started_at") or 0))
    model_ms: list[float] = []
    model_wall_ms: list[float] = []
    ttft_ms: list[float] = []
    inter_turn_ms: list[float] = []
    decode_ms: list[float] = []
    tokens = {"prompt": 0, "completion": 0, "cached": 0, "reasoning": 0, "reported": 0}
    tool_names: dict[str, int] = {}
    finish_reasons: dict[str, int] = {}
    per_exchange: list[dict[str, Any]] = []
    error_statuses = 0
    incomplete = 0
    prev_done: float | None = None
    for r in rows:
        started = r.get("started_at")
        up_started = r.get("upstream_started_at")
        up_done = r.get("upstream_done_at")
        idx = r.get("index")
        wall = (
            _ms(up_done - up_started)
            if isinstance(up_started, (int, float)) and isinstance(up_done, (int, float))
            else None
        )
        if wall is not None:
            model_wall_ms.append(wall)
        status = r.get("response_status")
        if isinstance(status, int) and status >= 400:
            error_statuses += 1
        if r.get("complete") is False:
            incomplete += 1
        row: dict[str, Any] = {
            "index": idx,
            "status": status,
            "request_bytes": r.get("request_bytes"),
            "response_bytes": r.get("response_bytes"),
            "chunk_count": r.get("chunk_count"),
            "complete": r.get("complete"),
            "model_ms": wall,
        }
        mono_start = r.get("upstream_started_mono_ns")
        blob = None
        if read_blob is not None and isinstance(idx, int):
            try:
                blob = read_blob(idx)
            except Exception:
                blob = None
        # chunk-derived timing: TTFT and streaming decode span (monotonic clock)
        chunks = r.get("_chunks")
        if isinstance(chunks, list) and chunks and isinstance(mono_start, (int, float)):
            first = chunks[0]
            last = chunks[-1]
            m0 = first.get("m") if isinstance(first, dict) else None
            m1 = last.get("m") if isinstance(last, dict) else None
            if isinstance(m0, (int, float)):
                ttft = round((m0 - mono_start) / 1e6, 2)
                if ttft >= 0:
                    ttft_ms.append(ttft)
                    row["ttft_ms"] = ttft
            if len(chunks) > 1 and isinstance(m0, (int, float)) and isinstance(m1, (int, float)) and m1 >= m0:
                decode = round((m1 - m0) / 1e6, 2)
                decode_ms.append(decode)
                row["decode_ms"] = decode
            if isinstance(m1, (int, float)):
                total = round((m1 - mono_start) / 1e6, 2)
                if total >= 0:
                    model_ms.append(total)
                    row["model_mono_ms"] = total
        elif wall is not None:
            model_ms.append(wall)
            # No monotonic anchor on the exchange record: approximate TTFT as
            # total wall time minus the streaming decode span measured from the
            # response chunks (when chunk timing is present).
            if (
                isinstance(chunks, list)
                and len(chunks) > 1
                and isinstance(chunks[0], dict)
                and isinstance(chunks[-1], dict)
            ):
                m0, m1 = chunks[0].get("m"), chunks[-1].get("m")
                if isinstance(m0, (int, float)) and isinstance(m1, (int, float)) and m1 >= m0:
                    decode = round((m1 - m0) / 1e6, 2)
                    decode_ms.append(decode)
                    row["decode_ms"] = decode
                    ttft = round(max(0.0, wall - decode), 2)
                    ttft_ms.append(ttft)
                    row["ttft_ms"] = ttft
        # inter-turn gap: previous response finished -> this request arrived
        if isinstance(prev_done, (int, float)) and isinstance(started, (int, float)):
            gap = round((started - prev_done) * 1000.0, 2)
            if gap >= 0:
                inter_turn_ms.append(gap)
                row["inter_turn_gap_ms"] = gap
        if isinstance(up_done, (int, float)):
            prev_done = up_done
        if blob is not None:
            usage = decode_response_usage(blob)
            if usage:
                tokens["reported"] += 1
                tokens["prompt"] += usage.get("prompt_tokens") or 0
                tokens["completion"] += usage.get("completion_tokens") or 0
                tokens["cached"] += usage.get("cached_tokens") or 0
                tokens["reasoning"] += usage.get("reasoning_tokens") or 0
                row["prompt_tokens"] = usage.get("prompt_tokens")
                row["completion_tokens"] = usage.get("completion_tokens")
            tc = decode_response_tool_calls(blob)
            for name in tc.get("tool_calls") or []:
                tool_names[name] = tool_names.get(name, 0) + 1
                row.setdefault("tool_calls", []).append(name)
            if tc.get("finish_reason"):
                fr = str(tc["finish_reason"])
                finish_reasons[fr] = finish_reasons.get(fr, 0) + 1
                row["finish_reason"] = fr
        per_exchange.append(row)
    return {
        "exchanges": len(rows),
        "error_responses": error_statuses,
        "incomplete_exchanges": incomplete,
        "tool_calls_total": sum(tool_names.values()),
        "tool_calls_per_turn": dist([float(len(e.get("tool_calls") or [])) for e in per_exchange]),
        "model_latency_ms": dist(model_ms),
        "model_wall_ms": dist(model_wall_ms),
        "ttft_ms": dist(ttft_ms),
        "decode_ms": dist(decode_ms),
        "inter_turn_gap_ms": dist(inter_turn_ms),
        "tokens": tokens,
        "tool_call_names": tool_names,
        "finish_reasons": finish_reasons,
        "per_exchange": per_exchange,
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            out.append(obj)
    return out


def summarize_run_dir(run_dir: Path, *, with_blobs: bool = True) -> dict[str, Any]:
    """Trajectory timing summary of one recording run directory."""
    run_dir = Path(run_dir)
    records = _load_jsonl(run_dir / "exchanges.jsonl")
    # enrich each record with its chunk timing file if present (monotonic clock)
    for r in records:
        idx = r.get("index")
        if not isinstance(idx, int):
            continue
        cpath = run_dir / "blobs" / f"resp-{idx:06d}.chunks.json"
        if cpath.is_file():
            try:
                r["_chunks"] = json.loads(cpath.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                pass
    reader = None
    if with_blobs:

        def _read_blob(index: int) -> bytes:
            return (run_dir / "blobs" / f"resp-{index:06d}.bin").read_bytes()

        reader = _read_blob
    summary = summarize_exchange_records(records, read_blob=reader)
    summary["run_id"] = run_dir.name
    # optional DSH session logs copied from the sandbox
    sessions = [parse_session_jsonl(p) for p in sorted(run_dir.glob("dsh_sessions/**/*.session.jsonl"))] + [
        parse_session_jsonl(p) for p in sorted(run_dir.glob("dsh_sessions/**/session.jsonl"))
    ]
    if sessions:
        summary["dsh_sessions"] = sessions
    return summary


def summarize_recording(recordings_dir: Path, recording_id: str, *, with_blobs: bool = True) -> dict[str, Any]:
    """Aggregate trajectory timing over all runs of one recording."""
    rec_dir = Path(recordings_dir) / recording_id
    runs_dir = rec_dir / "runs"
    runs = []
    if runs_dir.is_dir():
        for d in sorted(p for p in runs_dir.iterdir() if p.is_dir()):
            runs.append(summarize_run_dir(d, with_blobs=with_blobs))
    return aggregate_runs("record", runs)


def aggregate_runs(mode: str, runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Roll per-run trajectory summaries up into one batch summary."""
    keys = ("model_latency_ms", "model_wall_ms", "ttft_ms", "decode_ms", "inter_turn_gap_ms")
    merged_dist: dict[str, Any] = {}
    for k in keys:
        # derive from per_exchange for an exact pooled distribution
        merged_dist[k] = dist(
            [
                v
                for r in runs
                for e in (r.get("per_exchange") or [])
                for v in [_pick_exchange_value(e, k)]
                if isinstance(v, (int, float))
            ]
        )
    tokens = {"prompt": 0, "completion": 0, "cached": 0, "reasoning": 0, "reported": 0}
    tool_names: dict[str, int] = {}
    finish: dict[str, int] = {}
    exchanges = 0
    for r in runs:
        for k in tokens:
            tokens[k] += int((r.get("tokens") or {}).get(k) or 0)
        for name, cnt in (r.get("tool_call_names") or {}).items():
            tool_names[name] = tool_names.get(name, 0) + int(cnt)
        for fr, cnt in (r.get("finish_reasons") or {}).items():
            finish[fr] = finish.get(fr, 0) + int(cnt)
        exchanges += int(r.get("exchanges") or 0)
    return {
        "mode": mode,
        "runs": len(runs),
        "exchanges": exchanges,
        **merged_dist,
        "tokens": tokens,
        "tool_call_names": tool_names,
        "finish_reasons": finish,
    }


def _pick_exchange_value(e: dict[str, Any], key: str) -> Any:
    """Map pooled-distribution key to the per-exchange field name."""
    if key == "model_latency_ms":
        return e.get("model_ms")
    if key == "model_wall_ms":
        return e.get("model_ms")
    if key == "ttft_ms":
        return e.get("ttft_ms")
    if key == "decode_ms":
        return e.get("decode_ms")
    if key == "inter_turn_gap_ms":
        return e.get("inter_turn_gap_ms")
    return None


# ---------------------------------------------------------------------------
# DSH session.jsonl parsing (per-tool / per-step durations)
# ---------------------------------------------------------------------------
def parse_session_jsonl(events_or_path: list[dict[str, Any]] | Path | str) -> dict[str, Any]:
    """Extract tool and step timings from a DSH plaintext ``session.jsonl``.

    DSH emits ``step/start``, ``tool/call``, ``tool/result``, ``step/end`` and
    ``assistant/message`` events with millisecond timestamps in ``time``.
    """
    if isinstance(events_or_path, (str, Path)):
        p = Path(events_or_path)
        events = _load_jsonl(p)
        name = str(p)
    else:
        events = events_or_path
        name = None
    calls: dict[str, dict[str, Any]] = {}
    tool_events: list[dict[str, Any]] = []
    step_starts: dict[Any, float] = {}
    step_durations: list[float] = []
    step_count = 0
    assistant_count = 0
    for ev in events:
        if not isinstance(ev, dict):
            continue
        etype = ev.get("type")
        t = ev.get("time")
        data = ev.get("data") or {}
        if etype == "tool/call":
            cid = data.get("callId")
            if cid:
                calls[cid] = {"name": data.get("name"), "time": t, "step": data.get("step")}
        elif etype == "tool/result":
            msg = data.get("message") or {}
            src = msg.get("source") or {}
            cid = src.get("callId") or msg.get("toolCallId")
            call = calls.get(cid, {}) if cid else {}
            t0 = call.get("time")
            is_error = False
            for c in msg.get("content") or []:
                if isinstance(c, dict) and c.get("isError"):
                    is_error = True
            if isinstance(t, (int, float)) and isinstance(t0, (int, float)):
                tool_events.append(
                    {
                        "name": call.get("name") or "unknown",
                        "step": data.get("step"),
                        "callId": cid,
                        "start_ms": t0,
                        "end_ms": t,
                        "duration_ms": max(0.0, float(t - t0)),
                        "is_error": is_error,
                    }
                )
        elif etype == "step/start":
            step_count += 1
            step_starts[data.get("step", step_count)] = t
        elif etype == "step/end":
            st = step_starts.get(data.get("step"))
            if isinstance(t, (int, float)) and isinstance(st, (int, float)):
                step_durations.append(max(0.0, float(t - st)))
        elif etype == "assistant/message":
            assistant_count += 1
    by_tool: dict[str, list[float]] = {}
    for te in tool_events:
        by_tool.setdefault(te["name"], []).append(te["duration_ms"])
    durations = [te["duration_ms"] for te in tool_events]
    return {
        "file": name,
        "events": len(events),
        "steps": step_count,
        "assistant_messages": assistant_count,
        "tool_calls": len(tool_events),
        "tool_errors": sum(1 for te in tool_events if te["is_error"]),
        "tool_time_ms": dist(durations),
        "by_tool": {tname: {"calls": len(vals), **dist(vals)} for tname, vals in sorted(by_tool.items())},
        "steps_ms": dist(step_durations),
    }


# ---------------------------------------------------------------------------
# resource-side aggregation (AgentEnv probe samples) + cross-run comparison
# ---------------------------------------------------------------------------
def _vals(rows: list[dict[str, Any]], getter) -> list[float]:
    out: list[float] = []
    for r in rows:
        try:
            v = getter(r)
        except Exception:
            v = None
        if isinstance(v, (int, float)):
            out.append(float(v))
    return out


def summarize_resources(
    rows: list[dict[str, Any]], *, sandbox_lifetimes: list[dict[str, Any]] | None = None
) -> dict[str, Any]:
    """Aggregate AgentEnv resource probe samples (cgroup / slots / fc / API)."""
    rows = [r for r in rows if isinstance(r, dict)]
    cgroup_rows = [r.get("cgroup") or {} for r in rows]
    slot_rows = [s for r in rows for s in (r.get("slots") or [])]
    fc_rows = [r.get("fc") or {} for r in rows]
    out: dict[str, Any] = {
        "samples": len(rows),
        "first_ts": rows[0].get("ts") if rows else None,
        "last_ts": rows[-1].get("ts") if rows else None,
        "cgroup": {
            "cpu_cores": dist(_vals(cgroup_rows, lambda c: c.get("cpu_cores"))),
            "memory_current_bytes": dist(_vals(cgroup_rows, lambda c: c.get("memory_current_bytes"))),
            "memory_peak_bytes": max(_vals(cgroup_rows, lambda c: c.get("memory_peak_bytes")), default=None),
            "swap_current_bytes": dist(_vals(cgroup_rows, lambda c: c.get("swap_current_bytes"))),
            "throttle_pct_delta": dist(_vals(cgroup_rows, lambda c: c.get("throttle_pct_delta"))),
            "nr_throttled_total": round(sum(_vals(cgroup_rows, lambda c: c.get("nr_throttled"))), 0),
            "oom_kills_total": round(
                sum(_vals(cgroup_rows, lambda c: (c.get("memory_events") or {}).get("oom_kill"))), 0
            ),
            "cpu_max": next((c.get("cpu_max") for c in cgroup_rows if c.get("cpu_max")), None),
            "memory_max_bytes": next(
                (c.get("memory_max_bytes") for c in cgroup_rows if c.get("memory_max_bytes")), None
            ),
        },
        "firecracker": {
            "procs": dist(_vals(fc_rows, lambda f: f.get("count"))),
            "rss_bytes": dist(_vals(fc_rows, lambda f: f.get("rss_bytes"))),
            "pss_bytes": dist(_vals(fc_rows, lambda f: f.get("pss_bytes"))),
            "cpu_cores": dist(_vals(fc_rows, lambda f: f.get("cpu_cores"))),
            "pss_to_rss_ratio": dist(_vals(fc_rows, lambda f: f.get("pss_to_rss_ratio"))),
        },
        "slots": {
            "active_count": dist(_vals(rows, lambda r: r.get("slot_count"))),
            "cpu_cores_sum": dist(_vals(rows, lambda r: r.get("slot_cpu_cores_sum"))),
            "cpu_nr_throttled_max": max(_vals(slot_rows, lambda s: s.get("cpu_nr_throttled")), default=None),
            "cpu_throttled_usec_max": max(_vals(slot_rows, lambda s: s.get("cpu_throttled_usec")), default=None),
            "memory_current_bytes_max": max(_vals(slot_rows, lambda s: s.get("memory_current_bytes")), default=None),
            "oom_kill_max": max(
                _vals(slot_rows, lambda s: (s.get("memory_events") or {}).get("oom_kill")), default=None
            ),
        },
        "oversub": {
            "sandbox_count": dist(_vals(rows, lambda r: r.get("sandbox_count"))),
            "allocated_vcpu": dist(_vals(rows, lambda r: r.get("allocated_vcpu"))),
            "allocated_mem_mb": dist(_vals(rows, lambda r: r.get("allocated_mem_mb"))),
            "cpu_ratio": dist(_vals(rows, lambda r: (r.get("oversub") or {}).get("cpu_ratio"))),
            "mem_declared_ratio": dist(_vals(rows, lambda r: (r.get("oversub") or {}).get("mem_declared_ratio"))),
        },
        "numa": _last_numa(rows),
        "sandboxes": sandbox_lifetimes or [],
    }
    return out


def _last_numa(rows: list[dict[str, Any]]) -> dict[str, Any]:
    for r in reversed(rows):
        if r.get("numa"):
            return r["numa"]
    return {}


def comparison_row(summary: dict[str, Any]) -> dict[str, Any]:
    """Flatten one summary.json (system + resources + trajectory) for a table."""
    sysm = summary.get("system") or {}
    traj = summary.get("trajectory") or {}
    res = summary.get("resources") or {}
    cg = res.get("cgroup") or {}
    fc = res.get("firecracker") or {}
    ov = res.get("oversub") or {}
    metrics = sysm.get("metrics") or {}

    def m(name: str, field: str) -> Any:
        return (metrics.get(name) or {}).get(field)

    return {
        "mode": summary.get("mode"),
        "system": {
            "sample_count": sysm.get("sample_count"),
            "cpu_total_mean": m("cpu.total", "mean"),
            "cpu_total_p95": m("cpu.total", "p95"),
            "iowait_mean": m("cpu.iowait", "mean"),
            "mem_available_min_mib": m("mem.MemAvailable_mib", "min"),
            "psi_cpu_some_avg60_max": m("psi.cpu.some_avg60", "max"),
            "psi_memory_some_avg60_max": m("psi.memory.some_avg60", "max"),
            "psi_io_some_avg60_max": m("psi.io.some_avg60", "max"),
            "vmstat_oom_kill_delta": m("vmstat.oom_kill", "delta_total"),
        },
        "resources": {
            "cgroup_cpu_cores_mean": (cg.get("cpu_cores") or {}).get("mean"),
            "cgroup_cpu_cores_p95": (cg.get("cpu_cores") or {}).get("p95"),
            "cgroup_mem_current_max": (cg.get("memory_current_bytes") or {}).get("max"),
            "cgroup_mem_peak": cg.get("memory_peak_bytes"),
            "cgroup_throttle_pct_p95": (cg.get("throttle_pct_delta") or {}).get("p95"),
            "cgroup_oom_kills": cg.get("oom_kills_total"),
            "fc_rss_mean": (fc.get("rss_bytes") or {}).get("mean"),
            "fc_pss_mean": (fc.get("pss_bytes") or {}).get("mean"),
            "fc_pss_to_rss_mean": (fc.get("pss_to_rss_ratio") or {}).get("mean"),
            "fc_cpu_cores_mean": (fc.get("cpu_cores") or {}).get("mean"),
            "sandbox_count_max": (ov.get("sandbox_count") or {}).get("max"),
            "allocated_vcpu_max": (ov.get("allocated_vcpu") or {}).get("max"),
            "allocated_mem_mb_max": (ov.get("allocated_mem_mb") or {}).get("max"),
            "cpu_ratio_max": (ov.get("cpu_ratio") or {}).get("max"),
            "mem_declared_ratio_max": (ov.get("mem_declared_ratio") or {}).get("max"),
        },
        "trajectory": {
            "runs": traj.get("runs"),
            "succeeded": traj.get("succeeded"),
            "failed": traj.get("failed"),
            "wall_p95_s": (traj.get("wall_s") or {}).get("p95"),
            "exchanges": traj.get("exchanges_recorded", traj.get("exchanges_total")),
            "replay_misses": traj.get("replay_misses"),
            "reward_rate": traj.get("reward_rate"),
            "finished_rate": traj.get("finished_rate"),
            "model_latency_p50_ms": (traj.get("model_latency_ms") or {}).get("p50"),
            "model_latency_p95_ms": (traj.get("model_latency_ms") or {}).get("p95"),
            "ttft_p50_ms": (traj.get("ttft_ms") or {}).get("p50"),
            "inter_turn_gap_p50_ms": (traj.get("inter_turn_gap_ms") or {}).get("p50"),
            "inter_turn_gap_p95_ms": (traj.get("inter_turn_gap_ms") or {}).get("p95"),
            "inter_turn_gap_p99_ms": (traj.get("inter_turn_gap_ms") or {}).get("p99"),
            "tool_call_ms_p50": (traj.get("tool_time_ms") or {}).get("p50"),
            "tool_call_ms_p95": (traj.get("tool_time_ms") or {}).get("p95"),
            "tool_call_ms_p99": (traj.get("tool_time_ms") or {}).get("p99"),
        },
    }


def build_comparison(tags: dict[str, Path]) -> dict[str, Any]:
    """Collect each run's summary.json into a side-by-side comparison dict."""
    out: dict[str, Any] = {"tags": list(tags), "runs": {}}
    for tag, path in tags.items():
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            data = {}
        out["runs"][tag] = comparison_row(data)
    return out


_LABELS = [
    ("system", "sample_count", "samples"),
    ("system", "cpu_total_mean", "host cpu mean %"),
    ("system", "cpu_total_p95", "host cpu p95 %"),
    ("system", "iowait_mean", "host iowait mean %"),
    ("system", "mem_available_min_mib", "host mem avail min MiB"),
    ("system", "psi_cpu_some_avg60_max", "PSI cpu some avg60 max"),
    ("system", "psi_memory_some_avg60_max", "PSI mem some avg60 max"),
    ("system", "psi_io_some_avg60_max", "PSI io some avg60 max"),
    ("system", "vmstat_oom_kill_delta", "vmstat oom_kill delta"),
    ("resources", "cgroup_cpu_cores_mean", "cgroup cpu cores mean"),
    ("resources", "cgroup_cpu_cores_p95", "cgroup cpu cores p95"),
    ("resources", "cgroup_mem_current_max", "cgroup mem current max B"),
    ("resources", "cgroup_mem_peak", "cgroup mem peak B"),
    ("resources", "cgroup_throttle_pct_p95", "cgroup throttle pct p95"),
    ("resources", "cgroup_oom_kills", "cgroup oom kills"),
    ("resources", "fc_rss_mean", "firecracker rss mean B"),
    ("resources", "fc_pss_mean", "firecracker pss mean B"),
    ("resources", "fc_pss_to_rss_mean", "firecracker pss/rss mean"),
    ("resources", "fc_cpu_cores_mean", "firecracker cpu cores mean"),
    ("resources", "sandbox_count_max", "sandbox count max"),
    ("resources", "allocated_vcpu_max", "allocated vcpu max"),
    ("resources", "allocated_mem_mb_max", "allocated mem MB max"),
    ("resources", "cpu_ratio_max", "declared cpu oversub max"),
    ("resources", "mem_declared_ratio_max", "declared mem oversub max"),
    ("trajectory", "runs", "runs"),
    ("trajectory", "succeeded", "succeeded"),
    ("trajectory", "failed", "failed"),
    ("trajectory", "wall_p95_s", "wall p95 s"),
    ("trajectory", "exchanges", "exchanges"),
    ("trajectory", "replay_misses", "replay misses"),
    ("trajectory", "reward_rate", "reward rate"),
    ("trajectory", "finished_rate", "finished rate"),
    ("trajectory", "model_latency_p50_ms", "model latency p50 ms"),
    ("trajectory", "model_latency_p95_ms", "model latency p95 ms"),
    ("trajectory", "ttft_p50_ms", "TTFT p50 ms"),
    ("trajectory", "inter_turn_gap_p50_ms", "inter-turn gap p50 ms"),
    ("trajectory", "inter_turn_gap_p95_ms", "inter-turn gap p95 ms"),
    ("trajectory", "inter_turn_gap_p99_ms", "inter-turn gap p99 ms"),
    ("trajectory", "tool_call_ms_p50", "tool call p50 ms"),
    ("trajectory", "tool_call_ms_p95", "tool call p95 ms"),
    ("trajectory", "tool_call_ms_p99", "tool call p99 ms"),
]


def comparison_markdown(cmp: dict[str, Any]) -> str:
    """Render a comparison dict as a Markdown table (rows = metrics, cols = tags)."""
    tags = cmp.get("tags") or []
    lines = ["| metric | " + " | ".join(tags) + " |", "|---|" + "|".join(["---"] * len(tags)) + "|"]
    for sec, key, label in _LABELS:
        vals = []
        for tag in tags:
            v = ((cmp.get("runs", {}).get(tag) or {}).get(sec) or {}).get(key)
            if v is None:
                vals.append("-")
            elif isinstance(v, float):
                vals.append(f"{v:.3f}")
            else:
                vals.append(str(v))
        lines.append(f"| {label} | " + " | ".join(vals) + " |")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# replay serving timeline + DSH session directories
# ---------------------------------------------------------------------------
def summarize_replay_timeline(timelines: list[list[dict[str, Any]]]) -> dict[str, Any]:
    """Latency + inter-turn gaps measured on the replay boundary.

    Each timeline row is one served exchange ``{started_at, served_at, served_ms,
    pacing_pause_ms, recorded_model_ms}``. The inter-turn gap (this request's
    arrival minus previous response served) is the replay-side proxy for tool +
    agent execution time - the first thing oversubscription slows down.
    """
    served: list[float] = []
    recorded: list[float] = []
    gaps: list[float] = []
    pauses: list[float] = []
    for rows in timelines:
        ordered = sorted((r for r in rows if isinstance(r, dict)), key=lambda r: r.get("started_at") or 0)
        prev_served: float | None = None
        for r in ordered:
            if isinstance(r.get("served_ms"), (int, float)):
                served.append(float(r["served_ms"]))
            if isinstance(r.get("recorded_model_ms"), (int, float)):
                recorded.append(float(r["recorded_model_ms"]))
            if isinstance(r.get("pacing_pause_ms"), (int, float)):
                pauses.append(float(r["pacing_pause_ms"]))
            started = r.get("started_at")
            if prev_served is not None and isinstance(started, (int, float)):
                gap = (started - prev_served) * 1000.0
                if gap >= 0:
                    gaps.append(round(gap, 2))
            if isinstance(r.get("served_at"), (int, float)):
                prev_served = r["served_at"]
    return {
        "replay_model_ms": dist(served),
        "recorded_model_ms": dist(recorded),
        "replay_inter_turn_gap_ms": dist(gaps),
        "pacing_pause_ms": dist(pauses),
    }


def _session_files(root: Path) -> list[Path]:
    root = Path(root)
    if not root.is_dir():
        return []
    return sorted(set(root.rglob("session.jsonl")) | set(root.rglob("*.session.jsonl")))


def summarize_dsh_sessions_dir(root: Path) -> dict[str, Any]:
    """Aggregate DSH ``session.jsonl`` traces under ``root`` (one per run dir)."""
    files = _session_files(root)
    sessions = [parse_session_jsonl(f) for f in files]
    by_tool: dict[str, list[float]] = {}
    steps = 0
    tool_calls = 0
    tool_errors = 0
    for s in sessions:
        steps += s.get("steps", 0)
        tool_calls += s.get("tool_calls", 0)
        tool_errors += s.get("tool_errors", 0)
        for tname, block in (s.get("by_tool") or {}).items():
            by_tool.setdefault(tname, []).append(float(block.get("mean") or 0.0))
    return {
        "files": len(files),
        "steps": steps,
        "tool_calls": tool_calls,
        "tool_errors": tool_errors,
        "by_tool": {
            k: {"sessions": len(v), "mean_of_session_means_ms": round(sum(v) / len(v), 2) if v else None}
            for k, v in sorted(by_tool.items())
        },
        "sessions": sessions,
    }
