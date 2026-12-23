"""Post-run automatic analysis report: data CSV/JSON, figures and README.

Mirrors the manual analysis workflow used for the 50-concurrent recordings and
replays (host/guest timeseries, 8-stage wall-time breakdown, per-run tables)
but runs automatically at the end of ``gw-record`` / ``gw-replay``.

Layout under ``<report_dir>``::

    data/      runs_summary.csv, stage_durations.csv, stage_overall.json,
               overall_summary.json, host_timeseries.csv,
               swb_guest_timeseries.csv, per_sandbox_summary.csv,
               tool_by_run.csv, tool_aggregate.csv, compare_vs_record.csv,
               sandbox_declared.csv
    figures/   01,02,03,06,07,09,13,16,17,18,20,21 (shared chart set), plus
               stage_duration_stacked_abs / stage_share_stacked_pct for replay
    README.md  summary document

The stage definitions follow the recording analysis:

* ``startup``  run start -> sandbox create returned ok
* ``boot``     create ok -> first DSH ``step/start``
* ``model``    gateway boundary: sum(upstream_done_at - upstream_started_at)
* ``tool``     DSH ``tool/call`` -> ``tool/result``
* ``dsh_overhead`` DSH span - DSH model - tool
* ``eval``     ``extra_info.eval.eval_execution_time``
* ``framework_comm`` DSH model (step/start -> assistant/message) - gateway model
* ``finalize`` wall - the other seven stages

All statistics use the host wall clock in seconds. Guest-clock events from the
DSH ``session.jsonl`` are anchored on host time via the first gateway request.

Colleague-aligned launch / destroy columns (same definition as the two-node
report scripts in ``xiaoyiran/``):

* ``create_server_s``  AgentEnv server ``creating sandbox`` -> ``sandbox launch
  completed`` (ms from server.log / create_sandboxes.jsonl)
* ``launch_s``         sandbox ``created_ts`` -> DSH ``session.jsonl``
  ``createdAt`` (sandbox created -> agent session starts)
* ``destroy_tail_s``   last DSH session event -> sandbox lifecycle end
  (``ended_at`` / delete completion)
"""

from __future__ import annotations

import csv
import json
import re
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

STAGE_KEYS = [
    "startup_s",
    "boot_s",
    "model_s",
    "tool_s",
    "dsh_overhead_s",
    "eval_s",
    "framework_comm_s",
    "finalize_s",
]
STAGE_LABELS = [
    ("startup_s", "创建/拉起 startup", "#4C78A8"),
    ("boot_s", "沙箱启动+DSH首步 boot", "#72B7B2"),
    ("model_s", "模型响应 model(gateway)", "#F58518"),
    ("framework_comm_s", "框架通信开销 framework_comm", "#8C564B"),
    ("tool_s", "工具执行 tool", "#54A24B"),
    ("dsh_overhead_s", "DSH 开销 dsh_overhead", "#B279A2"),
    ("eval_s", "评分 eval", "#E45756"),
    ("finalize_s", "销毁/收尾 finalize(含拷贝)", "#2F4B7C"),
]
CHART_FILES = [
    "01_cpu_concurrency_timeseries.png",
    "02_memory_timeseries.png",
    "03_guest_timeseries.png",
    "06_run_stage_stacked_by_run.png",
    "07_model_latency_per_run.png",
    "09_model_latency_over_time.png",
    "13_exchanges_vs_duration.png",
    "16_stage_overall_share.png",
    "16b_stage_p50_share.png",
    "16c_stage_p95_share.png",
    "17_stage_mean_per_run.png",
    "18_e2e_time_composition_style1.png",
    "20_eval_time_distribution.png",
    "21_tool_time_by_tool.png",
]
# English labels for chart rendering (container hosts often lack CJK fonts;
# README keeps the Chinese descriptions).
#: start -> end boundary of each 8-stage metric (used by the README table).
STAGE_SPAN = {
    "startup_s": "run_task start（task.log 首行，客户端发起）→ 客户端收到 create sandbox ok",
    "boot_s": "create sandbox ok → DSH 首个 step/start（用首个 gateway 请求把 DSH 时钟锚定到 host 时间）",
    "model_s": "每次 gateway 调用 upstream_started_at → upstream_done_at（Σ，纯上游模型服务时间）",
    "framework_comm_s": "DSH step/start → assistant/message（Σ，DSH 口径 model）减去 gateway model",
    "tool_s": "DSH tool/call → tool/result（Σ，逐工具求和）",
    "dsh_overhead_s": "DSH session 首事件 → 末事件（跨度）减去 DSH model 与 tool；即 DSH 进程内的调度、prompt 组装/tokenize（发送前）、流式响应解析/落盘、session.jsonl 写入等开销",
    "eval_s": "沙箱内执行 eval 脚本 exec_shell 开始 → 返回（extra_info.eval.eval_execution_time）",
    "finalize_s": "余项：wall 减去以上 7 段（含销毁、回传、落盘、DSH session 拷贝）",
    "wall_s": "gateway run_task 开始 → 该 run gateway 结束（ended_at−started_at）",
}

CHART_STAGE_LABELS = [
    ("startup_s", "startup", "#4C78A8"),
    ("boot_s", "boot", "#72B7B2"),
    ("model_s", "model(gateway)", "#F58518"),
    ("framework_comm_s", "framework_comm", "#8C564B"),
    ("tool_s", "tool", "#54A24B"),
    ("dsh_overhead_s", "dsh_overhead", "#B279A2"),
    ("eval_s", "eval", "#E45756"),
    ("finalize_s", "finalize", "#2F4B7C"),
]
HOST_COLS = [
    "ts",
    "iso",
    "host_cpu_pct",
    "host_iowait_pct",
    "host_mem_used_pct",
    "load1",
    "load5",
    "load15",
    "sandbox_count",
    "swb_count",
    "allocated_vcpu",
    "allocated_mem_mb",
    "cg_cpu_cores",
    "cg_throttled_delta",
    "cg_throttle_pct_delta",
    "cg_mem_current_gb",
    "cg_mem_peak_gb",
    "cg_swap_gb",
    "cg_mem_events_max",
    "cg_mem_events_oom_kill",
    "fc_count",
    "fc_rss_gb",
    "fc_pss_gb",
    "fc_cpu_cores",
    "fc_pss_rss_ratio",
    "slot_count",
]

CRE_OK = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}).*create sandbox ok")
RUN_DONE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}).*run_task done")
DSH_DONE = re.compile(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}).*deepseek_harness: done rc=")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _iso(ts: float | None) -> str:
    if not isinstance(ts, (int, float)):
        return ""
    return datetime.fromtimestamp(ts, timezone.utc).isoformat(timespec="seconds")


def _stats(vals: list[Any]) -> dict[str, Any]:
    nums = sorted(float(v) for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool))
    if not nums:
        return {}
    n = len(nums)
    return {
        "n": n,
        "sum": round(sum(nums), 2),
        "mean": round(sum(nums) / n, 2),
        "min": round(nums[0], 2),
        "p50": round(nums[min(n - 1, int(round((n - 1) * 0.5)))], 2),
        "p95": round(nums[min(n - 1, int(round((n - 1) * 0.95)))], 2),
        "max": round(nums[-1], 2),
    }


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    with path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def _parse_host_ts(line: str, pattern: re.Pattern[str]) -> float | None:
    m = pattern.match(line)
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
        return None


def _parse_dsh_sessions(log_dir: Path) -> dict[str, Any] | None:
    files = sorted(log_dir.glob("dsh_sessions/*.jsonl")) if log_dir.is_dir() else []
    if not files:
        return None
    events: list[dict[str, Any]] = []
    for p in files[:1]:
        for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(ev, dict):
                events.append(ev)
    return _dsh_from_events(events)


def _dsh_from_events(events: list[dict[str, Any]]) -> dict[str, Any] | None:
    steps: dict[Any, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    tool_calls: dict[str, dict[str, Any]] = {}
    tool_durations: dict[str, list[float]] = defaultdict(list)
    all_ts: list[float] = []
    created_at: float | None = None
    for e in events:
        etype = e.get("type")
        if not isinstance(etype, str):
            continue
        if etype == "session" and isinstance(e.get("createdAt"), (int, float)):
            created_at = float(e["createdAt"]) / 1000.0
        raw_t = e.get("time")
        tm: float | None = None
        if isinstance(raw_t, (int, float)):
            tm = float(raw_t) / 1000.0
            all_ts.append(tm)
        data = e.get("data") or {}
        if not isinstance(data, dict):
            continue
        if etype in ("step/start", "assistant/message", "tool/call", "tool/result") and tm is not None:
            key = (data.get("turn"), data.get("step"))
            steps[key][etype].append(tm)
        if etype == "tool/call" and tm is not None:
            cid = data.get("callId")
            if cid:
                tool_calls[str(cid)] = {"name": str(data.get("name") or "unknown"), "t": tm}
        elif etype == "tool/result" and tm is not None:
            msg = data.get("message") or {}
            src = msg.get("source") if isinstance(msg, dict) else None
            cid = (src or {}).get("callId") or (msg.get("toolCallId") if isinstance(msg, dict) else None)
            call = tool_calls.get(str(cid)) if cid else None
            if call:
                tool_durations[call["name"]].append(max(0.0, tm - call["t"]))
    if not all_ts:
        return None
    model_t = 0.0
    tool_t = 0.0
    for v in steps.values():
        if "step/start" in v and "assistant/message" in v:
            model_t += max(0.0, v["assistant/message"][0] - v["step/start"][0])
        if "tool/call" in v and "tool/result" in v:
            tool_t += max(0.0, v["tool/result"][0] - v["tool/call"][0])
    first_step = min((v["step/start"][0] for v in steps.values() if "step/start" in v), default=None)
    return {
        "model_s": model_t,
        "tool_s": tool_t,
        "dsh_total_s": max(all_ts) - min(all_ts),
        "t0": min(all_ts),
        "t1": max(all_ts),
        "first_step": first_step,
        "steps": len(steps),
        "tool_durations": dict(tool_durations),
        "created_at": created_at,
    }


def _read_task_log(log_path: Path) -> dict[str, float | None]:
    out: dict[str, Any] = {
        "start": None,
        "create_ok": None,
        "dsh_done": None,
        "done": None,
        "sandbox_id": None,
        "copy_ms": None,
    }
    if not log_path.is_file():
        return out
    with log_path.open(encoding="utf-8", errors="replace") as fh:
        first = fh.readline()
        m = re.match(r"^(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})", first)
        if m:
            out["start"] = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
        fh.seek(0)
        for line in fh:
            if out["create_ok"] is None:
                t = _parse_host_ts(line, CRE_OK)
                if t is not None:
                    out["create_ok"] = t
                    m_sid = re.search(r"sandbox_id=([0-9a-f-]+)", line)
                    if m_sid:
                        out["sandbox_id"] = m_sid.group(1)
            if out["dsh_done"] is None:
                t = _parse_host_ts(line, DSH_DONE)
                if t is not None:
                    out["dsh_done"] = t
            if out["done"] is None:
                t = _parse_host_ts(line, RUN_DONE)
                if t is not None:
                    out["done"] = t
    return out


# ---------------------------------------------------------------------------
# colleague-aligned launch / destroy helpers (xiaoyiran/口径)
# ---------------------------------------------------------------------------
_SERVER_TS = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d+Z)")


def _empty_lifecycle() -> dict[str, float | None]:
    return {"creating": None, "launched": None, "delete_started": None, "deleted": None}


_SERVER_CREATING = re.compile(r"sandbox_id=([0-9a-f-]+)")
_SERVER_LAUNCHED = re.compile(r"sandbox_id=([0-9a-f-]+)")
_SERVER_DELETED = re.compile(r"sandbox_id=([0-9a-f-]+)")


_ANSI_RE = re.compile(r"\[[0-9;]*m")


def _server_ts(line: str) -> float | None:
    m = _SERVER_TS.match(_ANSI_RE.sub("", line))
    if not m:
        return None
    try:
        return datetime.strptime(m.group(1)[:26], "%Y-%m-%dT%H:%M:%S.%f").replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
        return None


def _parse_server_lifecycle(path: Path) -> dict[str, dict[str, float | None]]:
    """Extract per-sandbox server-side lifecycle timestamps from AgentEnv server.log.

    Mirrors the colleague's create_ms = creating sandbox -> sandbox launch
    completed and gives delete completion for the destroy tail.
    """
    out: dict[str, dict[str, float | None]] = {}
    if not path.is_file():
        return out
    try:
        fh = path.open(encoding="utf-8", errors="replace")
    except OSError:
        return out
    with fh:
        for line in fh:
            line = _ANSI_RE.sub("", line)
            if "sandbox_id=" not in line:
                continue
            if "creating sandbox" in line:
                ts = _server_ts(line)
                m = _SERVER_CREATING.search(line)
                if ts is not None and m:
                    out.setdefault(
                        m.group(1), {"creating": None, "launched": None, "delete_started": None, "deleted": None}
                    )["creating"] = ts
            elif "sandbox launch completed" in line:
                ts = _server_ts(line)
                m = _SERVER_LAUNCHED.search(line)
                if ts is not None and m:
                    out.setdefault(
                        m.group(1), {"creating": None, "launched": None, "delete_started": None, "deleted": None}
                    )["launched"] = ts
            elif "deleting sandbox" in line:
                ts = _server_ts(line)
                m = _SERVER_DELETED.search(line)
                if ts is not None and m:
                    out.setdefault(
                        m.group(1), {"creating": None, "launched": None, "delete_started": None, "deleted": None}
                    )["delete_started"] = ts
            elif "sandbox deleted" in line:
                ts = _server_ts(line)
                m = _SERVER_DELETED.search(line)
                if ts is not None and m:
                    out.setdefault(
                        m.group(1), {"creating": None, "launched": None, "delete_started": None, "deleted": None}
                    )["deleted"] = ts
    return out


def _parse_server_lifecycle_json(path: Path) -> dict[str, dict[str, float | None]]:
    """Per-sandbox lifecycle rows written by the 113 collector (server_lifecycle.jsonl)."""
    out: dict[str, dict[str, float | None]] = {}
    for d in _load_jsonl(path):
        sid = d.get("sandbox_id")
        if not isinstance(sid, str) or not sid:
            continue
        rec = out.setdefault(sid, _empty_lifecycle())
        for key in ("creating", "launched", "delete_started", "deleted"):
            v = d.get(key)
            if isinstance(v, (int, float)):
                rec[key] = float(v)
    return out


def _parse_iso_utc(value: Any) -> float | None:
    if not isinstance(value, str) or not value:
        return None
    txt = value.strip()
    if txt.endswith("Z"):
        txt = txt[:-1] + "+00:00"
    for cand in (txt[:26] + "+00:00" if len(txt) > 26 and txt[19] == "." else txt, txt[:19] + "+00:00"):
        try:
            dt = datetime.fromisoformat(cand.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt.timestamp()
        except ValueError:
            continue
    return None


def _sandbox_lifecycle_from_metrics(metrics_dir: Path) -> dict[str, dict[str, Any]]:
    """Per-sandbox lifecycle (started_at/end_at) from collector per_sandbox.jsonl."""
    out: dict[str, dict[str, Any]] = {}
    for d in _load_jsonl(metrics_dir / "per_sandbox.jsonl"):
        sid = d.get("sandbox_id")
        if not isinstance(sid, str) or not sid:
            continue
        alias = d.get("alias") or ""
        tag = d.get("owner_tag")
        if not ((isinstance(tag, str) and tag) or alias.startswith("swb-")):
            continue
        rec = out.setdefault(sid, {"started_at": None, "end_at": None, "alias": alias})
        st = _parse_iso_utc(d.get("started_at"))
        en = _parse_iso_utc(d.get("end_at"))
        if st is not None:
            rec["started_at"] = st
        if en is not None:
            rec["end_at"] = en
    return out


def _created_at_from_dsh(dsh: dict[str, Any] | None) -> float | None:
    if not dsh:
        return None
    v = dsh.get("created_at")
    return float(v) if isinstance(v, (int, float)) else None


def _pct(values: list[float], p: float) -> float | None:
    vals = sorted(values)
    if not vals:
        return None
    return round(vals[min(len(vals) - 1, int(round((len(vals) - 1) * p)))], 2)


def _pct_n(values: list[Any], p: float) -> float:
    """Nearest-rank percentile over numeric values (0.0 when empty)."""
    vals = sorted(float(v) for v in values if isinstance(v, (int, float)))
    if not vals:
        return 0.0
    return vals[min(len(vals) - 1, max(0, int(round((len(vals) - 1) * p))))]


# ---------------------------------------------------------------------------
# data aggregation
# ---------------------------------------------------------------------------
def _read_system_by_ts(metrics_dir: Path) -> dict[float, dict[str, Any]]:
    out: dict[float, dict[str, Any]] = {}
    for d in _load_jsonl(metrics_dir / "system.jsonl"):
        ts = d.get("ts")
        if isinstance(ts, (int, float)):
            out[round(float(ts), 2)] = d
    return out


def _build_host_timeseries(
    metrics_dir: Path,
    owner_filter: bool,
    run_ids: set[str] | None,
    lo: float | None,
    hi: float | None,
) -> list[dict[str, Any]]:
    sys_by_ts = _read_system_by_ts(metrics_dir)
    rows: list[dict[str, Any]] = []
    swb_active: dict[float, set[str]] = defaultdict(set)
    for d in _load_jsonl(metrics_dir / "per_sandbox.jsonl"):
        ts = d.get("ts")
        if not isinstance(ts, (int, float)):
            continue
        if lo is not None and ts < lo:
            continue
        if hi is not None and ts > hi:
            continue
        if not owner_filter:
            continue
        alias = d.get("alias") or ""
        if alias.startswith("swb-") or (run_ids and alias in run_ids):
            swb_active[round(float(ts), 2)].add(str(d.get("sandbox_id")))
    for d in _load_jsonl(metrics_dir / "resources.jsonl"):
        ts = d.get("ts")
        if not isinstance(ts, (int, float)):
            continue
        if lo is not None and ts < lo:
            continue
        if hi is not None and ts > hi:
            continue
        s = sys_by_ts.get(round(float(ts), 2)) or {}
        cpu = s.get("cpu") or {}
        mem = s.get("mem") or {}
        la = s.get("loadavg") or {}
        cg = d.get("cgroup") or {}
        fc = d.get("fc") or {}
        ev = cg.get("memory_events") or {}
        mem_total = mem.get("MemTotal_mib") or 0
        mem_avail = mem.get("MemAvailable_mib")
        rows.append(
            {
                "ts": ts,
                "iso": _iso(ts),
                "host_cpu_pct": cpu.get("total", ""),
                "host_iowait_pct": cpu.get("iowait", ""),
                "host_mem_used_pct": round(100.0 * (1 - mem_avail / mem_total), 2)
                if mem_avail is not None and mem_total
                else "",
                "load1": la.get("load1", ""),
                "load5": la.get("load5", ""),
                "load15": la.get("load15", ""),
                "sandbox_count": d.get("sandbox_count_all", d.get("sandbox_count", "")),
                "swb_count": len(swb_active.get(round(float(ts), 2), ())),
                "allocated_vcpu": d.get("allocated_vcpu", ""),
                "allocated_mem_mb": d.get("allocated_mem_mb", ""),
                "cg_cpu_cores": cg.get("cpu_cores", ""),
                "cg_throttled_delta": cg.get("nr_throttled_delta", ""),
                "cg_throttle_pct_delta": cg.get("throttle_pct_delta", ""),
                "cg_mem_current_gb": round((cg.get("memory_current_bytes") or 0) / 2**30, 4),
                "cg_mem_peak_gb": round((cg.get("memory_peak_bytes") or 0) / 2**30, 4),
                "cg_swap_gb": round((cg.get("swap_current_bytes") or 0) / 2**30, 4),
                "cg_mem_events_max": ev.get("max", ""),
                "cg_mem_events_oom_kill": ev.get("oom_kill", ""),
                "fc_count": fc.get("count", ""),
                "fc_rss_gb": round((fc.get("rss_bytes") or 0) / 2**30, 4),
                "fc_pss_gb": round((fc.get("pss_bytes") or 0) / 2**30, 4),
                "fc_cpu_cores": fc.get("cpu_cores", ""),
                "fc_pss_rss_ratio": fc.get("pss_to_rss_ratio", ""),
                "slot_count": d.get("slot_count", ""),
            }
        )
    return rows


def _build_guest_timeseries(
    metrics_dir: Path,
    owner_filter: bool,
    run_ids: set[str] | None,
    lo: float | None,
    hi: float | None,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    guest_ts: dict[float, dict[str, float]] = defaultdict(lambda: {"n": 0, "cpu": 0.0, "mem": 0.0, "cache": 0.0})
    sandboxes: dict[str, dict[str, Any]] = {}
    for d in _load_jsonl(metrics_dir / "per_sandbox.jsonl"):
        ts = d.get("ts")
        if not isinstance(ts, (int, float)):
            continue
        if lo is not None and ts < lo:
            continue
        if hi is not None and ts > hi:
            continue
        alias = d.get("alias") or ""
        if owner_filter:
            tag = d.get("owner_tag")
            is_mine = (isinstance(tag, str) and bool(tag)) or alias.startswith("swb-")
            if run_ids and alias in run_ids:
                is_mine = True
            if not is_mine:
                continue
        g = d.get("guest") or {}
        if not isinstance(g, dict) or not g:
            continue
        gc = g.get("cpuUsedPct")
        gm = g.get("memUsed")
        gk = g.get("memCache")
        a = guest_ts[round(float(ts), 2)]
        a["n"] += 1
        if isinstance(gc, (int, float)):
            a["cpu"] += gc
        if isinstance(gm, (int, float)):
            a["mem"] += gm
        if isinstance(gk, (int, float)):
            a["cache"] += gk
        s = sandboxes.setdefault(
            alias,
            {
                "alias": alias,
                "sandbox_id": d.get("sandbox_id"),
                "cpu_count": d.get("cpu_count"),
                "memory_mb": d.get("memory_mb"),
                "first_ts": ts,
                "last_ts": ts,
                "guest_cpu": [],
                "guest_mem": [],
                "guest_cache": [],
                "n": 0,
            },
        )
        s["last_ts"] = ts
        s["n"] += 1
        if isinstance(gc, (int, float)):
            s["guest_cpu"].append(gc)
        if isinstance(gm, (int, float)):
            s["guest_mem"].append(gm)
        if isinstance(gk, (int, float)):
            s["guest_cache"].append(gk)
    rows: list[dict[str, Any]] = []
    for ts in sorted(guest_ts):
        a = guest_ts[ts]
        if a["n"]:
            rows.append(
                {
                    "ts": ts,
                    "n": a["n"],
                    "guest_cpu_sum": round(a["cpu"], 3),
                    "guest_cpu_mean": round(a["cpu"] / a["n"], 3),
                    "guest_mem_sum_gb": round(a["mem"] / 2**30, 4),
                    "guest_mem_max_gb": round(a["mem"] / a["n"] / 2**30, 4),
                    "guest_cache_sum_gb": round(a["cache"] / 2**30, 4),
                }
            )
    return rows, sandboxes


def _build_per_sandbox(metrics_dir: Path) -> list[dict[str, Any]]:
    seen: dict[str, dict[str, Any]] = {}
    for d in _load_jsonl(metrics_dir / "per_sandbox.jsonl"):
        sid = d.get("sandbox_id")
        alias = d.get("alias") or ""
        if not isinstance(sid, str) or not sid:
            continue
        tag = d.get("owner_tag")
        if not ((isinstance(tag, str) and tag) or alias.startswith("swb-")):
            continue
        s = seen.setdefault(
            sid,
            {
                "alias": alias,
                "sandbox_id": sid,
                "owner_tag": tag or "",
                "cpu_count": d.get("cpu_count"),
                "memory_mb": d.get("memory_mb"),
                "first_ts": None,
                "last_ts": None,
                "guest_cpu": [],
                "guest_mem": [],
                "guest_cache": [],
                "n": 0,
            },
        )
        ts = d.get("ts")
        if isinstance(ts, (int, float)):
            s["first_ts"] = ts if s["first_ts"] is None else min(s["first_ts"], ts)
            s["last_ts"] = ts if s["last_ts"] is None else max(s["last_ts"], ts)
        s["n"] += 1
        g = d.get("guest") or {}
        if isinstance(g, dict):
            for key, target in (("cpuUsedPct", "guest_cpu"), ("memUsed", "guest_mem"), ("memCache", "guest_cache")):
                v = g.get(key)
                if isinstance(v, (int, float)):
                    s[target].append(v)
    rows = []
    for s in sorted(seen.values(), key=lambda x: x["alias"]):
        first, last = s["first_ts"], s["last_ts"]
        gc, gm, gk = s["guest_cpu"], s["guest_mem"], s["guest_cache"]
        rows.append(
            {
                "alias": s["alias"],
                "sandbox_id": s["sandbox_id"],
                "owner_tag": s["owner_tag"],
                "cpu_count": s["cpu_count"],
                "memory_mb": s["memory_mb"],
                "first_ts": round(first, 1) if first is not None else "",
                "last_ts": round(last, 1) if last is not None else "",
                "lifetime_s": round(last - first, 1) if first is not None and last is not None else "",
                "samples": s["n"],
                "guest_cpu_mean": round(sum(gc) / len(gc), 3) if gc else "",
                "guest_cpu_max": round(max(gc), 3) if gc else "",
                "guest_mem_mean_gb": round(sum(gm) / len(gm) / 2**30, 4) if gm else "",
                "guest_mem_max_gb": round(max(gm) / 2**30, 4) if gm else "",
                "guest_cache_max_gb": round(max(gk) / 2**30, 4) if gk else "",
            }
        )
    return rows


def _build_declared_sandboxes(metrics_dir: Path, sandboxes: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Declared (cpuCount/memoryMB) inventory for this job's sandboxes, from per_sandbox rows."""
    by_alias: dict[str, dict[str, Any]] = {}
    for d in _load_jsonl(metrics_dir / "per_sandbox.jsonl"):
        alias = d.get("alias") or ""
        sid = d.get("sandbox_id")
        if not isinstance(sid, str):
            continue
        tag = d.get("owner_tag")
        if not ((isinstance(tag, str) and tag) or alias.startswith("swb-")):
            continue
        row = by_alias.setdefault(
            sid,
            {
                "sandbox_id": sid,
                "alias": alias,
                "owner_tag": tag or "",
                "cpu_count": d.get("cpu_count"),
                "memory_mb": d.get("memory_mb"),
                "started_at": d.get("started_at"),
                "end_at": d.get("end_at"),
            },
        )
        for k in ("cpu_count", "memory_mb", "started_at", "end_at"):
            if row.get(k) in (None, "") and d.get(k) not in (None, ""):
                row[k] = d.get(k)
    return sorted(by_alias.values(), key=lambda x: x["alias"])


def _runtime_from_metrics(metrics_dir: Path) -> dict[str, Any]:
    """Overall runtime/resource summary from the collector's own summary.json."""
    for cand in (metrics_dir / "collector_summary.json", metrics_dir / "summary.json"):
        if cand.is_file():
            try:
                data = json.loads(cand.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if cand.name == "collector_summary.json":
                return {"system": data.get("system"), "resources": data.get("resources"), "host": data.get("host")}
            return {
                "system": data.get("system"),
                "resources": data.get("resources"),
                "trajectory": data.get("trajectory"),
            }
    return {}


# ---------------------------------------------------------------------------
# per-run analysis
# ---------------------------------------------------------------------------
def analyze(
    *,
    mode: str,
    recording_id: str,
    recordings_dir: Path,
    log_root: Path,
    metrics_dir: Path,
    outcomes: list[Any],
    sandbox_tag: str | None = None,
    replay_report: dict[str, Any] | None = None,
    recording_for_replay: Path | None = None,
) -> dict[str, Any]:
    """Compute all ``data/`` tables; returns a context dict for charts/README."""
    data: dict[str, Any] = {"mode": mode, "recording_id": recording_id}
    rec_dir = Path(recordings_dir) / recording_id
    reports: dict[str, dict[str, Any]] = {}
    replay_run_map: dict[str, str] = {}
    if replay_report:
        replay_run_map = {str(k): str(v) for k, v in (replay_report.get("run_map") or {}).items()}
        for r in replay_report.get("runs", []):
            reports[str(r.get("run_id"))] = r
    outcomes_by_id = {o.run_id: o for o in outcomes}
    run_ids = list(outcomes_by_id)
    run_rows: list[dict[str, Any]] = []
    stage_rows: list[dict[str, Any]] = []
    tool_by_run: dict[tuple[str, str], dict[str, Any]] = {}
    exch_latency: list[tuple[float, float]] = []
    all_model_lat: list[float] = []
    # colleague-aligned launch/destroy inputs
    server_lc = _parse_server_lifecycle_json(metrics_dir / "server_lifecycle.jsonl")
    for sid, rec in _parse_server_lifecycle(metrics_dir / "server.log").items():
        cur = server_lc.setdefault(sid, _empty_lifecycle())
        for key in ("creating", "launched", "delete_started", "deleted"):
            if cur.get(key) is None and rec.get(key) is not None:
                cur[key] = rec[key]
    sb_lc = _sandbox_lifecycle_from_metrics(metrics_dir)

    for run_id in sorted(run_ids):
        outcome = outcomes_by_id[run_id]
        rep = reports.get(run_id) or {}
        recorded_id = replay_run_map.get(run_id) or rep.get("recorded_id") or run_id
        rec_run_dir = rec_dir / "runs" / recorded_id if mode == "replay" else rec_dir / "runs" / run_id
        if mode == "replay" and not rec_run_dir.is_dir():
            rec_run_dir = rec_dir / "runs" / run_id
        ex_path = rec_run_dir / "exchanges.jsonl"
        exchanges = _load_jsonl(ex_path)
        wall = float(outcome.wall_s or 0.0)
        extra = outcome.extra_info or {}
        ev = extra.get("eval") or {}
        ai = extra.get("agent_info") or {}
        tl = _read_task_log(Path(log_root) / run_id / "task.log")
        dsh = _parse_dsh_sessions(Path(log_root) / run_id)
        # gateway model time (recorded exchanges; for replay the same recording is replayed)
        gw_model = 0.0
        lat_s: list[float] = []
        prompt_tok = comp_tok = incomplete = retried = 0
        for e in exchanges:
            if not e.get("complete"):
                incomplete += 1
            if e.get("retry"):
                retried += 1
            us, ud = e.get("upstream_started_at"), e.get("upstream_done_at")
            if isinstance(us, (int, float)) and isinstance(ud, (int, float)) and e.get("complete"):
                dt = ud - us
                lat_s.append(dt)
                gw_model += dt
                exch_latency.append((us, dt))
            idx = e.get("index")
            if isinstance(idx, int) and mode == "record":
                try:
                    blob = json.loads((rec_run_dir / "blobs" / f"resp-{idx:06d}.bin").read_text(encoding="utf-8"))
                    usage = blob.get("usage") or {}
                    prompt_tok += int(usage.get("prompt_tokens") or 0)
                    comp_tok += int(usage.get("completion_tokens") or 0)
                except Exception:
                    pass
        if mode == "replay":
            # In replay the recording's exchange timestamps are NOT the replay's
            # own latency: the replay client serves each response from
            # outcome.timeline (waiting the paced delay). Use the replay's real
            # wait (started_at -> served_at) so 8 stages add up to replay wall
            # and finalize is not driven negative/zero.
            tl_events = [e for e in (getattr(outcome, "timeline", None) or []) if isinstance(e, dict)]
            if tl_events:
                r_lat: list[float] = []
                gw_model = 0.0
                for tl_ev in tl_events:
                    st_, sv = tl_ev.get("started_at"), tl_ev.get("served_at")
                    if isinstance(st_, (int, float)) and isinstance(sv, (int, float)):
                        dt = max(0.0, sv - st_)
                        r_lat.append(dt)
                        gw_model += dt
                        exch_latency.append((st_, dt))
                lat_s = r_lat
        all_model_lat.extend(lat_s)
        started = float(outcome.started_at or 0.0)
        t_create = tl.get("create_ok")
        startup = (t_create - started) if t_create is not None else None
        if dsh and t_create is not None and exchanges:
            # Anchor DSH (guest) time onto the host clock with the first gateway
            # model call. In replay, ``exchanges.jsonl`` carries the *recording's*
            # timestamps; the replay's own request times live in ``outcome.timeline``
            # so use those when available (otherwise boot collapses to 0).
            first_ex_start = None
            tl_events = getattr(outcome, "timeline", None) or []
            tl_starts = [
                ev["started_at"]
                for ev in tl_events
                if isinstance(ev, dict) and isinstance(ev.get("started_at"), (int, float))
            ]
            if tl_starts:
                first_ex_start = min(tl_starts)
            if first_ex_start is None:
                for e in exchanges:
                    if isinstance(e.get("started_at"), (int, float)):
                        first_ex_start = e["started_at"]
                        break
            anchor = dsh["first_step"] if dsh["first_step"] is not None else dsh["t0"]
            offset = (first_ex_start - anchor) if first_ex_start is not None else 0.0
            t_dsh_start = dsh["t0"] + offset
            boot = max(0.0, t_dsh_start - t_create)
            dsh_model = dsh["model_s"]
            tool_s = dsh["tool_s"]
            overhead = max(0.0, dsh["dsh_total_s"] - dsh_model - tool_s)
            fw_comm = max(0.0, dsh_model - gw_model)
            steps = dsh["steps"]
            for name, durs in (dsh.get("tool_durations") or {}).items():
                a = tool_by_run.setdefault((run_id, name), {"calls": 0, "total_s": 0.0, "max_s": 0.0})
                a["calls"] += len(durs)
                a["total_s"] += sum(durs)
                if durs:
                    a["max_s"] = max(a["max_s"], max(durs))
        else:
            boot = dsh_model = tool_s = overhead = fw_comm = None
            steps = None
        eval_s = float(ev.get("eval_execution_time") or 0.0)
        # --- colleague-aligned launch / destroy (xiaoyiran口径) ---
        sb_id = tl.get("sandbox_id")
        lc = sb_lc.get(str(sb_id)) if sb_id else None
        slc = server_lc.get(str(sb_id)) if sb_id else None
        create_server_s = None
        if slc and slc.get("creating") is not None and slc.get("launched") is not None:
            create_server_s = max(0.0, float(slc["launched"]) - float(slc["creating"]))
        launch_s = None
        dsh_created = dsh.get("created_at") if dsh else None
        if isinstance(dsh_created, (int, float)):
            sandbox_created = lc.get("started_at") if lc else None
            if sandbox_created is None:
                sandbox_created = t_create
            if sandbox_created is not None:
                launch_s = max(0.0, float(dsh_created) - float(sandbox_created))
        destroy_tail_s = None
        if dsh and isinstance(dsh.get("t1"), (int, float)):
            # Actual delete completion only (server_lifecycle.jsonl / server.log).
            # The API ``endAt`` (per_sandbox.end_at) is the *scheduled expiry*,
            # not the kill time, so it must not be used here.
            end_ts = None
            if slc and slc.get("deleted") is not None:
                end_ts = float(slc["deleted"])
            elif slc and slc.get("delete_started") is not None:
                end_ts = float(slc["delete_started"])
            if end_ts is not None:
                destroy_tail_s = max(0.0, end_ts - float(dsh["t1"]))
        parts = [startup, boot, gw_model, tool_s, overhead, eval_s, fw_comm]
        if any(p is None for p in parts):
            finalize = None
        else:
            finalize = wall - sum(float(p) for p in parts if p is not None)
            if finalize < 0:
                # replay wall-clock pacing can make the anchored parts add up to
                # slightly more than the run wall; never emit a negative stage
                finalize = 0.0
        resolved = ev.get("resolved")
        if resolved is None:
            resolved = extra.get("resolved")
        run_rows.append(
            {
                "run_id": run_id,
                "recorded_id": recorded_id,
                "reward": outcome.reward,
                "finished": outcome.finished,
                "resolved": resolved,
                "exit_code": ai.get("exit_code"),
                "exchanges": len(exchanges),
                "incomplete_exchanges": incomplete,
                "retried_exchanges": retried,
                "matched": rep.get("matched", ""),
                "total": rep.get("total", ""),
                "misses": rep.get("misses", ""),
                "remaining": rep.get("remaining", ""),
                "skipped_retries": rep.get("skipped_retries", ""),
                "wall_s": round(wall, 2),
                "startup_s": round(startup, 2) if startup is not None else "",
                "boot_s": round(boot, 2) if boot is not None else "",
                "model_s": round(gw_model, 2),
                "tool_s": round(tool_s, 2) if tool_s is not None else "",
                "dsh_overhead_s": round(overhead, 2) if overhead is not None else "",
                "eval_s": round(eval_s, 3),
                "eval_completed": bool(ev.get("eval_completed")),
                "finalize_s": round(finalize, 2) if finalize is not None else "",
                "create_server_s": round(create_server_s, 3) if create_server_s is not None else "",
                "launch_s": round(launch_s, 2) if launch_s is not None else "",
                "destroy_tail_s": round(destroy_tail_s, 2) if destroy_tail_s is not None else "",
                "steps": steps if steps is not None else "",
                "model_p50_s": round(statistics.median(lat_s), 2) if lat_s else "",
                "model_p95_s": round(_pct(lat_s, 0.95), 2) if lat_s else "",
                "model_max_s": round(max(lat_s), 2) if lat_s else "",
                "framework_comm_s": round(fw_comm, 2) if fw_comm is not None else "",
                "prompt_tokens_total": prompt_tok if mode == "record" else "",
                "completion_tokens_total": comp_tok if mode == "record" else "",
                "fail_to_pass_ok": ev.get("fail_to_pass_ok"),
                "pass_to_pass_ok": ev.get("pass_to_pass_ok"),
                "num_tests_parsed": ev.get("num_tests_parsed"),
                "error": outcome.error,
            }
        )
        stage_rows.append(
            {
                "run_id": run_id,
                "resolved": resolved,
                "finished": outcome.finished,
                "reward": outcome.reward,
                "exit_code": ai.get("exit_code"),
                "exchanges": len(exchanges),
                "wall_s": round(wall, 2),
                "startup_s": round(startup, 2) if startup is not None else 0.0,
                "boot_s": round(boot, 2) if boot is not None else 0.0,
                "model_s": round(gw_model, 2),
                "tool_s": round(tool_s, 2) if tool_s is not None else 0.0,
                "dsh_overhead_s": round(overhead, 2) if overhead is not None else 0.0,
                "eval_s": round(eval_s, 3),
                "framework_comm_s": round(fw_comm, 2) if fw_comm is not None else 0.0,
                "finalize_s": round(finalize, 2) if finalize is not None else 0.0,
                "create_server_s": round(create_server_s, 3) if create_server_s is not None else "",
                "launch_s": round(launch_s, 2) if launch_s is not None else "",
                "destroy_tail_s": round(destroy_tail_s, 2) if destroy_tail_s is not None else "",
            }
        )

    data["run_rows"] = run_rows
    data["stage_rows"] = stage_rows
    data["exch_latency"] = sorted(exch_latency)
    data["all_model_lat"] = all_model_lat
    data["tool_by_run"] = tool_by_run

    # time window
    starts = [float(o.started_at) for o in outcomes if isinstance(o.started_at, (int, float))]
    ends = [float(o.ended_at) for o in outcomes if isinstance(o.ended_at, (int, float))]
    lo = (min(starts) - 30) if starts else None
    hi = (max(ends) + 300) if ends else None
    data["lo"], data["hi"] = lo, hi
    data["run_window"] = (min(starts), max(ends)) if starts and ends else (None, None)
    data["metrics_dir"] = str(metrics_dir)
    data["sandbox_tag"] = sandbox_tag
    data["has_metrics"] = bool(
        (metrics_dir / "resources.jsonl").is_file() and _load_jsonl(metrics_dir / "resources.jsonl")
    )
    return data


def _write_tables(data: dict[str, Any], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    run_rows = data["run_rows"]
    stage_rows = data["stage_rows"]

    def write_csv(name: str, rows: list[dict[str, Any]], cols: list[str] | None = None) -> None:
        if not rows:
            return
        with (out / name).open("w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=cols or list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    write_csv("runs_summary.csv", run_rows)
    write_csv("stage_durations.csv", stage_rows)

    totals = {k: round(sum(float(r.get(k) or 0.0) for r in stage_rows), 2) for k in STAGE_KEYS}
    totals["wall_s"] = round(sum(float(r.get("wall_s") or 0.0) for r in stage_rows), 2)
    grand = totals["wall_s"] or 1.0
    stage_overall = {
        "runs": len(stage_rows),
        "total_wall_s": totals["wall_s"],
        "totals_s": totals,
        "shares_pct": {k: round(100.0 * v / grand, 4) for k, v in totals.items() if k != "wall_s"},
        "per_run_mean_s": {
            k: round(statistics.mean([float(r.get(k) or 0.0) for r in stage_rows]), 2) for k in STAGE_KEYS
        }
        if stage_rows
        else {},
        "per_run_p50_s": {k: round(_pct_n([float(r.get(k) or 0.0) for r in stage_rows], 0.50), 2) for k in STAGE_KEYS}
        if stage_rows
        else {},
        "per_run_p95_s": {k: round(_pct_n([float(r.get(k) or 0.0) for r in stage_rows], 0.95), 2) for k in STAGE_KEYS}
        if stage_rows
        else {},
        "per_run_p99_s": {k: round(_pct_n([float(r.get(k) or 0.0) for r in stage_rows], 0.99), 2) for k in STAGE_KEYS}
        if stage_rows
        else {},
        "per_run_max_s": {k: round(max([float(r.get(k) or 0.0) for r in stage_rows]), 2) for k in STAGE_KEYS}
        if stage_rows
        else {},
    }
    # share of p50 / p95 stage times (each stat normalised to its own 8-stage sum)
    for stat_key, tag in (("per_run_p50_s", "p50"), ("per_run_p95_s", "p95")):
        tot = sum(float(stage_overall[stat_key][k]) for k in STAGE_KEYS) or 1.0
        stage_overall[f"shares_pct_{tag}"] = {
            k: round(100.0 * float(stage_overall[stat_key][k]) / tot, 4) for k in STAGE_KEYS
        }
    (out / "stage_overall.json").write_text(json.dumps(stage_overall, indent=2, ensure_ascii=False), encoding="utf-8")
    data["stage_overall"] = stage_overall

    # host / guest timeseries
    metrics_dir = Path(data["metrics_dir"])
    host_rows: list[dict[str, Any]] = []
    guest_rows: list[dict[str, Any]] = []
    per_sandbox_rows: list[dict[str, Any]] = []
    declared_rows: list[dict[str, Any]] = []
    if data["has_metrics"]:
        host_rows = _build_host_timeseries(metrics_dir, True, None, data["lo"], data["hi"])
        guest_rows, sandboxes = _build_guest_timeseries(metrics_dir, True, None, data["lo"], data["hi"])
        per_sandbox_rows = _build_per_sandbox(metrics_dir)
        declared_rows = _build_declared_sandboxes(metrics_dir, sandboxes)
        if host_rows:
            write_csv("host_timeseries.csv", host_rows, HOST_COLS)
        write_csv("swb_guest_timeseries.csv", guest_rows)
        write_csv("per_sandbox_summary.csv", per_sandbox_rows)
        write_csv("sandbox_declared.csv", declared_rows)
    data["host_rows"] = host_rows
    data["guest_rows"] = guest_rows
    data["per_sandbox_rows"] = per_sandbox_rows
    data["declared_rows"] = declared_rows

    # tool tables
    tool_agg: dict[str, dict[str, Any]] = {}
    for (_rid, name), a in sorted(data["tool_by_run"].items()):
        g = tool_agg.setdefault(name, {"tool": name, "calls": 0, "total_s": 0.0})
        g["calls"] += a["calls"]
        g["total_s"] += a["total_s"]
    tool_rows = [
        {
            "run_id": rid,
            "tool": name,
            "calls": a["calls"],
            "total_s": round(a["total_s"], 3),
            "max_s": round(a["max_s"], 3),
        }
        for (rid, name), a in sorted(data["tool_by_run"].items())
    ]
    tool_agg_rows = [
        {
            "tool": name,
            "calls": g["calls"],
            "total_s": round(g["total_s"], 3),
            "mean_s": round(g["total_s"] / g["calls"], 4),
        }
        for name, g in sorted(tool_agg.items())
    ]
    write_csv("tool_by_run.csv", tool_rows)
    write_csv("tool_aggregate.csv", tool_agg_rows)
    data["tool_agg_rows"] = tool_agg_rows

    # overall summary
    def nums(key: str) -> list[float]:
        out_: list[float] = []
        for r in run_rows:
            v = r.get(key)
            if v in ("", None):
                continue
            try:
                out_.append(float(v))
            except (TypeError, ValueError):
                continue
        return out_

    host_stats = {}
    for k in (
        "host_cpu_pct",
        "host_iowait_pct",
        "host_mem_used_pct",
        "load1",
        "cg_cpu_cores",
        "fc_cpu_cores",
        "cg_mem_current_gb",
        "cg_mem_peak_gb",
        "fc_rss_gb",
        "fc_pss_gb",
        "fc_pss_rss_ratio",
        "cg_swap_gb",
        "sandbox_count",
        "swb_count",
        "slot_count",
        "cg_throttled_delta",
        "cg_throttle_pct_delta",
        "cg_mem_events_oom_kill",
    ):
        out_: list[float] = []
        for r in host_rows:
            v = r.get(k)
            if v in ("", None):
                continue
            try:
                out_.append(float(v))
            except (TypeError, ValueError):
                continue
        host_stats[k] = _stats(out_)
    declared_vcpu = sum(int(r.get("cpu_count") or 0) for r in declared_rows)
    declared_mem_mb = sum(int(r.get("memory_mb") or 0) for r in declared_rows)
    overall = {
        "mode": data["mode"],
        "recording_id": data["recording_id"],
        "runs": len(run_rows),
        "finished_runs": sum(1 for r in run_rows if r.get("finished")),
        "resolved_runs": sum(1 for r in run_rows if r.get("resolved") is True),
        "unresolved_runs": sum(1 for r in run_rows if r.get("resolved") is False),
        "eval_timeout_runs": sum(1 for r in run_rows if float(r.get("eval_s") or 0) >= 599),
        "total_exchanges": int(sum(nums("exchanges"))),
        "incomplete_exchanges": int(sum(nums("incomplete_exchanges"))),
        "retried_exchanges": int(sum(nums("retried_exchanges"))),
        "matched_total": int(sum(nums("matched"))),
        "misses_total": int(sum(nums("misses"))),
        "remaining_total": int(sum(nums("remaining"))),
        "exchanges": _stats(nums("exchanges")),
        "wall_s": _stats(nums("wall_s")),
        "startup_s": _stats(nums("startup_s")),
        "boot_s": _stats(nums("boot_s")),
        "steps": _stats(nums("steps")),
        "eval_s": _stats(nums("eval_s")),
        "framework_comm_s": _stats(nums("framework_comm_s")),
        "model_latency_p50_s": _stats(nums("model_p50_s")),
        "create_server_s": _stats(nums("create_server_s")),
        "launch_s": _stats(nums("launch_s")),
        "destroy_tail_s": _stats(nums("destroy_tail_s")),
        "prompt_tokens_total": _stats(nums("prompt_tokens_total")),
        "completion_tokens_total": _stats(nums("completion_tokens_total")),
        "run_window_iso": [_iso(data["run_window"][0]), _iso(data["run_window"][1])],
        "host_metrics": host_stats,
        "declared": {
            "sandboxes": len(declared_rows),
            "allocated_vcpu": declared_vcpu,
            "allocated_mem_mb": declared_mem_mb,
        },
        "per_sandbox": {
            "count": len(per_sandbox_rows),
            "lifetime_s": _stats(
                [float(r["lifetime_s"]) for r in per_sandbox_rows if isinstance(r.get("lifetime_s"), (int, float))]
            ),
            "guest_cpu_max": _stats(
                [
                    float(r["guest_cpu_max"])
                    for r in per_sandbox_rows
                    if isinstance(r.get("guest_cpu_max"), (int, float))
                ]
            ),
            "guest_mem_max_gb": _stats(
                [
                    float(r["guest_mem_max_gb"])
                    for r in per_sandbox_rows
                    if isinstance(r.get("guest_mem_max_gb"), (int, float))
                ]
            ),
        },
        "sandbox_tag": data.get("sandbox_tag"),
    }
    (out / "overall_summary.json").write_text(json.dumps(overall, indent=2, ensure_ascii=False), encoding="utf-8")
    data["overall"] = overall


def _write_compare(data: dict[str, Any], out: Path, recording_rec_dir: Path | None) -> list[dict[str, Any]]:
    if recording_rec_dir is None:
        return []
    rec_stage = recording_rec_dir / "data" / "stage_durations.csv"
    rec_runs = recording_rec_dir / "data" / "runs_summary.csv"
    if not rec_stage.is_file():
        return []
    with rec_stage.open(encoding="utf-8") as fh:
        rec_rows = list(csv.DictReader(fh))
    rec_wall = sum(float(r.get("wall_s") or 0.0) for r in rec_rows) or 1.0
    cur_wall = sum(float(r.get("wall_s") or 0.0) for r in data["stage_rows"]) or 1.0
    rows: list[dict[str, Any]] = []
    for k in STAGE_KEYS:
        rv = sum(float(r.get(k) or 0.0) for r in rec_rows)
        cv = sum(float(r.get(k) or 0.0) for r in data["stage_rows"])
        rows.append(
            {
                "stage": k,
                "record_s": round(rv, 1),
                "replay_s": round(cv, 1),
                "record_share_pct": round(100.0 * rv / rec_wall, 3),
                "replay_share_pct": round(100.0 * cv / cur_wall, 3),
                "record_mean_s": round(rv / len(rec_rows), 2),
                "replay_mean_s": round(cv / max(1, len(data["stage_rows"])), 2),
            }
        )
    with (out / "compare_vs_record.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    data["compare_stage"] = rows
    # per-run wall ratio/reward match
    per_run = []
    if rec_runs.is_file():
        with rec_runs.open(encoding="utf-8") as fh:
            for rr in csv.DictReader(fh):
                rid = rr["run_id"]
                cr = next((x for x in data["run_rows"] if x.get("recorded_id") == rid), None)
                if not cr:
                    continue
                rw = float(rr.get("wall_s") or 0.0)
                per_run.append(
                    {
                        "run_id": cr["run_id"],
                        "recorded_id": rid,
                        "record_wall_s": round(rw, 2),
                        "replay_wall_s": cr["wall_s"],
                        "wall_ratio": round(cr["wall_s"] / rw, 4) if rw else "",
                        "reward_match": str(rr.get("reward")) == str(cr.get("reward")),
                        "finished_match": str(rr.get("finished")) == str(cr.get("finished")),
                    }
                )
    data["compare_runs"] = per_run
    if per_run:
        with (out / "compare_vs_record_runs.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(per_run[0].keys()))
            w.writeheader()
            w.writerows(per_run)
    return rows


def _write_report(
    data: dict[str, Any],
    report_dir: Path,
    *,
    recording_for_replay: Path | None,
    host_metrics_dir: Path | None,
) -> None:
    data_dir = report_dir / "data"
    fig_dir = report_dir / "figures"
    _write_tables(data, data_dir)
    if data["mode"] == "replay":
        _write_compare(data, data_dir, recording_for_replay)
    figures = draw_charts(data, data_dir, fig_dir, recording_dir=recording_for_replay)
    write_readme(data, report_dir, figures)
    if host_metrics_dir is not None and host_metrics_dir.is_dir():
        try:
            import shutil

            for name in (
                "system.jsonl",
                "resources.jsonl",
                "per_sandbox.jsonl",
                "cgroup_slots.jsonl",
                "server_lifecycle.jsonl",
                "server.log",
            ):
                src = host_metrics_dir / name
                if src.is_file():
                    shutil.copy2(src, data_dir / f"host_{name}")
        except OSError:
            pass


# ---------------------------------------------------------------------------
# charts
# ---------------------------------------------------------------------------
def draw_charts(
    data: dict[str, Any],
    data_dir: Path,
    fig_dir: Path,
    *,
    recording_dir: Path | None = None,
) -> list[str]:
    """Render the shared chart set. Returns the figure file names written."""
    fig_dir.mkdir(parents=True, exist_ok=True)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.dates as mdates
        import matplotlib.pyplot as plt
        import numpy as np
        import pandas as pd
    except Exception:  # pragma: no cover - plotting is optional
        return []
    plt.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "WenQuanYi Zen Hei",
        "Noto Sans CJK SC",
        "DejaVu Sans",
    ]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["figure.dpi"] = 130
    plt.rcParams["savefig.dpi"] = 150
    plt.rcParams["axes.grid"] = True
    plt.rcParams["grid.alpha"] = 0.3
    plt.rcParams["axes.spines.top"] = False
    plt.rcParams["axes.spines.right"] = False
    mode = data["mode"]
    # English chart text on purpose: container hosts ship DejaVu Sans only and
    # CJK glyphs render as empty boxes (tofu). README keeps the Chinese wording.
    title_mode = "record" if mode == "record" else "replay"
    rid = data["recording_id"]
    written: list[str] = []

    def save(fig: Any, name: str) -> None:
        fig.tight_layout()
        fig.savefig(fig_dir / name)
        plt.close(fig)
        written.append(name)

    def short(s: Any, n: int = 36) -> str:
        return str(s).replace(f"{rid}-", "").replace("__", "/")[:n]

    # 01 CPU & concurrency
    hrows = data.get("host_rows") or []
    if hrows:
        h = pd.DataFrame(hrows)
        h["dt"] = pd.to_datetime(h["ts"], unit="s", utc=True).dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
        fig, ax = plt.subplots(figsize=(12, 4.2))
        ax.plot(h["dt"], pd.to_numeric(h["host_cpu_pct"], errors="coerce"), lw=0.8, label="host CPU % [percent]")
        ax.plot(h["dt"], pd.to_numeric(h["cg_cpu_cores"], errors="coerce"), lw=0.8, label="aenv cgroup CPU cores")
        ax.plot(h["dt"], pd.to_numeric(h["fc_cpu_cores"], errors="coerce"), lw=0.8, label="firecracker CPU cores (sum)")
        ax2 = ax.twinx()
        ax2.plot(
            h["dt"],
            pd.to_numeric(h["sandbox_count"], errors="coerce"),
            color="gray",
            lw=0.8,
            ls="--",
            label="sandboxes (API all)",
        )
        ax2.plot(h["dt"], h["swb_count"], color="#E4007F", lw=0.8, label="swb-* / owned sandboxes (this job)")
        ax2.set_ylabel("sandbox count")
        ax2.spines["top"].set_visible(False)
        ax2.grid(False)
        ax.set_title(f"{rid} {title_mode}: CPU utilization & sandbox concurrency over time")
        ax.set_ylabel("percent / cores")
        a, b = ax.get_legend_handles_labels()
        c, d = ax2.get_legend_handles_labels()
        ax.legend(a + c, b + d, loc="upper right", ncol=2, fontsize=8)
        ax.xaxis.set_major_locator(mdates.MinuteLocator(interval=5))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        save(fig, "01_cpu_concurrency_timeseries.png")

        fig, ax = plt.subplots(figsize=(12, 4.2))
        ax.plot(h["dt"], h["cg_mem_current_gb"], lw=0.8, label="aenv cgroup mem current [GB]")
        ax.plot(h["dt"], h["fc_rss_gb"], lw=0.8, label="firecracker RSS sum [GB]")
        ax.plot(h["dt"], h["fc_pss_gb"], lw=0.8, label="firecracker PSS sum [GB]")
        ax.plot(h["dt"], h["cg_swap_gb"], lw=0.8, label="cgroup swap [GB]")
        ax2 = ax.twinx()
        ax2.plot(
            h["dt"],
            pd.to_numeric(h["host_mem_used_pct"], errors="coerce"),
            color="gray",
            lw=0.8,
            ls="--",
            label="host mem used %",
        )
        ax2.set_ylabel("host mem used %")
        ax2.spines["top"].set_visible(False)
        ax2.grid(False)
        ax.set_title(f"{rid} {title_mode}: memory over time")
        ax.set_ylabel("GB")
        a, b = ax.get_legend_handles_labels()
        c, d = ax2.get_legend_handles_labels()
        ax.legend(a + c, b + d, loc="upper right", fontsize=8)
        ax.xaxis.set_major_locator(mdates.MinuteLocator(interval=5))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        save(fig, "02_memory_timeseries.png")

    grows = data.get("guest_rows") or []
    if grows:
        g = pd.DataFrame(grows)
        g["dt"] = pd.to_datetime(g["ts"], unit="s", utc=True).dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
        vcpu = 2.0
        if data.get("per_sandbox_rows"):
            cc = [r.get("cpu_count") for r in data["per_sandbox_rows"] if r.get("cpu_count")]
            if cc:
                vcpu = float(Counter(cc).most_common(1)[0][0])
        g["guest_cpu_cores_sum"] = g["guest_cpu_sum"] / 100.0 * vcpu
        fig, ax = plt.subplots(figsize=(12, 4.2))
        ax.plot(g["dt"], g["guest_cpu_cores_sum"], lw=0.8, label="guest CPU cores sum (owned) [cores]")
        ax2 = ax.twinx()
        ax2.plot(g["dt"], g["guest_mem_sum_gb"], color="#F58518", lw=0.8, label="guest mem used sum [GB]")
        ax2.plot(g["dt"], g["guest_cache_sum_gb"], color="#54A24B", lw=0.8, label="guest mem cache sum [GB]")
        ax.set_ylabel("guest CPU cores")
        ax2.set_ylabel("GB")
        ax2.spines["top"].set_visible(False)
        ax2.grid(False)
        ax.set_title(f"{rid} {title_mode}: guest (in-sandbox) metrics over time, owned sandboxes only")
        a, b = ax.get_legend_handles_labels()
        c, d = ax2.get_legend_handles_labels()
        ax.legend(a + c, b + d, loc="upper right", fontsize=8)
        ax.xaxis.set_major_locator(mdates.MinuteLocator(interval=5))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        save(fig, "03_guest_timeseries.png")

    r = pd.DataFrame(data["run_rows"])
    st = pd.DataFrame(data["stage_rows"])
    if r.empty:
        return written
    # 06 stacked by run
    rr5 = st.sort_values("wall_s")
    y5 = np.arange(len(rr5))
    fig, ax = plt.subplots(figsize=(11, 8.5))
    left = np.zeros(len(rr5))
    for key, label, color in CHART_STAGE_LABELS:
        vals = pd.to_numeric(rr5[key], errors="coerce").fillna(0.0).values / 60.0
        ax.barh(y5, vals, left=left, color=color, label=label)
        left += vals
    ax.set_yticks(y5)
    ax.set_yticklabels([short(x) for x in rr5["run_id"]], fontsize=6.3)
    ax.set_xlabel("minutes")
    ax.set_title(f"{title_mode}: per-run end-to-end time composition by stage (8 stages, minutes)")
    ax.legend(loc="lower right", fontsize=7.5)
    save(fig, "06_run_stage_stacked_by_run.png")

    # 07 model latency per run
    rr3 = r.sort_values("model_p50_s")
    fig, ax = plt.subplots(figsize=(11, 7.5))
    idx = np.arange(len(rr3))
    p50 = pd.to_numeric(rr3["model_p50_s"], errors="coerce").fillna(0.0)
    p95 = pd.to_numeric(rr3["model_p95_s"], errors="coerce").fillna(0.0)
    ax.barh(idx, p50, label="p50 (s)")
    ax.barh(idx, (p95 - p50).clip(lower=0), left=p50, alpha=0.5, label="p95-p50 extra (s)")
    ax.set_yticks(idx)
    ax.set_yticklabels([short(x) for x in rr3["run_id"]], fontsize=6.5)
    ax.set_xlabel("seconds per model request")
    ax.set_title(f"{title_mode}: per-run model request latency (p50 / p95), gateway boundary")
    ax.legend()
    save(fig, "07_model_latency_per_run.png")

    # 09 model latency over time
    ex_lat = data.get("exch_latency") or []
    if ex_lat:
        fig, ax = plt.subplots(figsize=(12, 3.8))
        ax.scatter(
            [datetime.fromtimestamp(x[0], timezone.utc).replace(tzinfo=None) + pd.Timedelta(hours=8) for x in ex_lat],
            [x[1] for x in ex_lat],
            s=5,
            alpha=0.5,
            color="#4C78A8",
        )
        ax.set_ylabel("model request latency (s)")
        ax.set_title(f"{title_mode}: model requests latency over time (source: recorded exchanges)")
        ax.xaxis.set_major_locator(mdates.MinuteLocator(interval=5))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
        save(fig, "09_model_latency_over_time.png")

    # 13 exchanges vs duration
    fig, ax = plt.subplots(figsize=(7, 5))
    cols = ["#54A24B" if str(x) == "True" else "#E45756" for x in r["resolved"]]
    ax.scatter(
        pd.to_numeric(r["exchanges"], errors="coerce"), pd.to_numeric(r["wall_s"], errors="coerce") / 60.0, c=cols
    )
    for _, row in r.iterrows():
        try:
            ax.annotate(
                short(row["run_id"], 20), (float(row["exchanges"]), float(row["wall_s"]) / 60.0), fontsize=5, alpha=0.7
            )
        except (TypeError, ValueError):
            continue
    ax.set_xlabel("exchanges")
    ax.set_ylabel("wall minutes")
    ax.set_title(f"{title_mode}: exchanges vs wall duration (green=resolved, red=unresolved)")
    save(fig, "13_exchanges_vs_duration.png")

    # 16 overall shares (donut + log bars): total, p50, p95
    so = data["stage_overall"]
    labels = [lbl for _, lbl, _ in CHART_STAGE_LABELS]
    colors = [c for _, _, c in CHART_STAGE_LABELS]
    grand_total = float(so["totals_s"]["wall_s"]) or 1.0
    for stat_key, _share_key, fname, what, _ in (
        ("totals_s", "shares_pct", "16_stage_overall_share.png", "total wall", ""),
        ("per_run_p50_s", "shares_pct_p50", "16b_stage_p50_share.png", "per-run p50", ""),
        ("per_run_p95_s", "shares_pct_p95", "16c_stage_p95_share.png", "per-run p95", ""),
    ):
        vals = [float(so[stat_key].get(k, 0.0)) for k, _, _ in CHART_STAGE_LABELS]
        grand = grand_total if stat_key == "totals_s" else (sum(vals) or 1.0)
        pcts = [100.0 * v / grand for v in vals]
        # colleague-aligned server-side create time: annotated *after* the
        # startup value label (not a separate bar; not part of the 8-stage shares)
        ov_ = data.get("overall") or {}
        cs = ov_.get("create_server_s") or {}
        if stat_key == "totals_s":
            cs_val = cs.get("sum")
        elif stat_key == "per_run_p50_s":
            cs_val = cs.get("p50")
        else:
            cs_val = cs.get("p95")
        fig = plt.figure(figsize=(13, 6.4))
        gs = fig.add_gridspec(1, 2, width_ratios=[1.05, 1.0])
        ax = fig.add_subplot(gs[0, 0])
        wedges, _ = ax.pie(
            vals if sum(vals) > 0 else [1],
            colors=colors,
            startangle=90,
            counterclock=False,
            wedgeprops={"width": 0.36, "edgecolor": "white", "linewidth": 1.5},
        )
        ax.text(0, 0.08, what, ha="center", va="center", fontsize=12, fontweight="bold")
        if stat_key == "totals_s":
            center_txt = f"{grand / 60:.1f} min\\n({grand / 3600:.2f} h)"
        else:
            center_txt = f"{grand:.1f} s\\n(sum of 8 stage {what.split()[-1]}s)"
        ax.text(0, -0.12, center_txt, ha="center", va="center", fontsize=11)
        ax.set_title(
            f"{rid} {title_mode}: 8-stage composition ({what}, {len(data['stage_rows'])} runs)", fontsize=12.5, pad=12
        )
        for wdg, _l, p in zip(wedges, labels, pcts, strict=True):
            if p >= 4.0:
                ang = (wdg.theta2 + wdg.theta1) / 2.0
                ax.text(
                    np.cos(np.deg2rad(ang)) * 0.82,
                    np.sin(np.deg2rad(ang)) * 0.82,
                    f"{p:.2f}%",
                    ha="center",
                    va="center",
                    fontsize=10,
                    fontweight="bold",
                    color="#333333",
                )
        ax2 = fig.add_subplot(gs[0, 1])
        yy = np.arange(len(labels))[::-1]
        ax2.barh(yy, vals, color=colors)
        ax2.set_xscale("log")
        ax2.set_yticks(yy)
        ax2.set_yticklabels(labels, fontsize=9.5)
        ax2.set_xlabel("seconds (log)")
        ax2.set_xlim(min(0.5, max(0.01, min(vals) * 0.5)), max(vals) * 5 or 1.0)
        ax2.set_title(f"stage {what} and share", fontsize=12.5, pad=12)
        ax2.grid(axis="x", alpha=0.3)
        for yi, (_l, v, p) in zip(yy, zip(labels, vals, pcts, strict=True), strict=True):
            txt = f"{v:,.2f} s ({p:.2f}%)"
            if _l == labels[0] and isinstance(cs_val, (int, float)) and cs_val > 0:
                txt += f"   |   create_server {float(cs_val):.3f} s (server launch)"
            ax2.text(max(v, 0.01) * 1.25, yi, txt, va="center", fontsize=8.5)
        fig.suptitle(
            f"{rid} {len(data['stage_rows'])} concurrent end-to-end {mode}: 8-stage wall-time composition ({what})",
            fontsize=14,
            fontweight="bold",
            y=0.98,
        )
        fig.tight_layout(rect=(0, 0.04, 1, 0.94))
        fig.savefig(fig_dir / fname)
        plt.close(fig)
        written.append(fname)

    # 17 mean per run
    mean = so["per_run_mean_s"]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    y_labels = [s[1] for s in CHART_STAGE_LABELS][::-1]
    y_vals = [float(mean[s[0]]) for s in CHART_STAGE_LABELS][::-1]
    ax.barh(y_labels, y_vals, color=colors[::-1])
    ax.set_xscale("log")
    ax.set_xlabel("mean seconds per run (log)")
    ax.set_title(f"{title_mode}: mean 8-stage duration per run ({len(data['stage_rows'])} runs)")
    for i, v in enumerate(y_vals):
        ax.text(max(v, 0.01) * 1.1, i, f"{v:.2f}s", va="center", fontsize=8)
    save(fig, "17_stage_mean_per_run.png")

    # 18 style1 grouped stacked + overlay
    d = st.copy()
    groups: list[tuple[str, Any]] = [
        ("all", d),
        ("resolved=True", d[d["resolved"] == True]),  # noqa: E712
        ("unresolved", d[d["resolved"] == False]),  # noqa: E712
        ("rc=0", d[d["exit_code"] == 0]),
        ("rc!=0", d[d["exit_code"] != 0]),
        ("eval>1s", d[pd.to_numeric(d["eval_s"], errors="coerce") > 1]),
    ]
    groups = [
        (f"{n} ({len(gg)} run)" if "\n" not in n else n.replace(" run", f" ({len(gg)} run)"), gg)
        for n, gg in groups
        if len(gg) > 0
    ]
    pers = [
        ("startup", "startup_s", "#9E9E9E"),
        ("boot", "boot_s", "#72B7B2"),
        ("model", "model_s", "#1F77B4"),
        ("framework_comm", "framework_comm_s", "#8C564B"),
        ("tool", "tool_s", "#54A24B"),
        ("dsh_overhead", "dsh_overhead_s", "#9467BD"),
        ("eval", "eval_s", "#E45756"),
        ("finalize", "finalize_s", "#2F4B7C"),
    ]
    glines = [
        ("model % of e2e", "model_s", "#9467BD", "s", "-"),
        ("tool % of e2e", "tool_s", "#FF7F0E", "o", "-"),
        ("eval % of e2e", "eval_s", "#D62728", "D", ":"),
    ]
    rows18 = []
    for name, gg in groups:
        parts = {k: float(pd.to_numeric(gg[col], errors="coerce").fillna(0.0).sum()) for k, col, _ in pers}
        total = sum(parts.values()) or 1.0
        pct = {k: 100.0 * v / total for k, v in parts.items()}
        lpct = {
            ln: 100.0 * float(pd.to_numeric(gg[col], errors="coerce").fillna(0.0).sum()) / total
            for ln, col, _, _, _ in glines
        }
        rows18.append({"name": name, "total": total, "parts": parts, "pct": pct, "lpct": lpct, "n": len(gg)})
    x = np.arange(len(rows18))
    fig, ax = plt.subplots(figsize=(18, 8.4))
    w = 0.68
    bottom = np.zeros(len(rows18))
    for k, _col, color in pers:
        vk = np.array([rr["parts"][k] for rr in rows18])
        ax.bar(x, vk, w, bottom=bottom, color=color, label=k, edgecolor="white", linewidth=0.5)
        for i, rr in enumerate(rows18):
            if rr["pct"][k] >= 1.2:
                ax.text(
                    x[i],
                    bottom[i] + vk[i] / 2,
                    f"{k} {rr['pct'][k]:.1f}%",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if color not in ("#BBBBBB", "#9E9E9E", "#72B7B2") else "#222222",
                )
        bottom += vk
    max_total = max(rr["total"] for rr in rows18) or 1.0
    for i, rr in enumerate(rows18):
        ax.text(x[i], rr["total"] + max_total * 0.012, f"{rr['total']:,.0f}s", ha="center", va="bottom", fontsize=9.5)
    ax.set_ylim(0, max_total * 1.18)
    ax.set_xticks(x)
    ax.set_xticklabels([rr["name"] for rr in rows18], fontsize=9)
    ax.set_ylabel("stage seconds")
    ax.set_title(
        f"End-to-end wall-time composition (absolute seconds, {rid}, {len(data['stage_rows'])} concurrent {mode}, 8 stages)",
        fontsize=15,
        fontweight="bold",
        pad=12,
    )
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax2 = ax.twinx()
    for ln, _col, color, marker, ls in glines:
        ys = [rr["lpct"][ln] for rr in rows18]
        ax2.plot(x, ys, marker=marker, color=color, ls=ls, lw=2.2, ms=7, label=ln)
        for i, yv in enumerate(ys):
            ax2.text(
                x[i],
                yv + 3.0,
                f"{yv:.1f}%",
                ha="center",
                fontsize=7.5,
                color=color,
                bbox={"facecolor": "white", "alpha": 0.65, "edgecolor": "none", "pad": 0.5},
            )
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("share of e2e (%)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.10), ncol=4, fontsize=9, framealpha=0.95)
    allp = rows18[0]["pct"]
    head = (
        f"e2e: model {allp['model']:.2f}% | tool {allp['tool']:.2f}% | eval {allp['eval']:.2f}% | "
        f"startup+boot {allp['startup'] + allp['boot']:.2f}% | framework_comm {allp['framework_comm']:.2f}% | "
        f"dsh_overhead {allp['dsh_overhead']:.2f}% | finalize {allp['finalize']:.2f}%"
    )
    fig.text(0.5, 0.965, "\u2460 " + head, ha="center", va="top", fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0.01, 0.16, 0.99, 0.925))
    fig.savefig(fig_dir / "18_e2e_time_composition_style1.png")
    plt.close(fig)
    written.append("18_e2e_time_composition_style1.png")

    # 20 eval time distribution
    fig, ax = plt.subplots(figsize=(8, 4))
    evv = pd.to_numeric(r["eval_s"], errors="coerce").fillna(0.0).clip(lower=0.05)
    ax.hist(np.log10(evv), bins=20, color="#E45756")
    ax.set_xlabel("log10(eval seconds)")
    ax.set_ylabel("runs")
    ax.set_title(f"{title_mode}: eval time distribution ({len(r)} runs)")
    save(fig, "20_eval_time_distribution.png")

    # 21 tool time by tool
    ta = pd.DataFrame(data.get("tool_agg_rows") or [])
    if not ta.empty:
        fig, ax = plt.subplots(figsize=(7, 3.2))
        ax.bar(ta["tool"], ta["total_s"], color=["#54A24B", "#F58518", "#4C78A8"][: len(ta)])
        ax.set_ylabel(f"total tool seconds ({len(r)} runs)")
        ax.set_title(f"{title_mode}: tool time by tool (from DSH session.jsonl)")
        for i, row in ta.iterrows():
            ax.text(i, row["total_s"], f"{row['total_s']:.1f}s / {int(row['calls'])}", ha="center", va="bottom")
        save(fig, "21_tool_time_by_tool.png")

    # Replay/record stage detail charts (abs + pct)
    if not st.empty and mode == "replay":
        dd = st.sort_values("wall_s").copy()
        dd["label"] = dd["run_id"].astype(str).str.replace(f"{rid}-", "", regex=False).str[:26]
        y = np.arange(len(dd))
        for name, pct_mode in (("stage_duration_stacked_abs.png", False), ("stage_share_stacked_pct.png", True)):
            fig, ax = plt.subplots(figsize=(11, 8.5))
            left = np.zeros(len(dd))
            for key, label, color in CHART_STAGE_LABELS:
                vals = pd.to_numeric(dd[key], errors="coerce").fillna(0.0).values
                vals = (
                    vals / pd.to_numeric(dd["wall_s"], errors="coerce").fillna(1.0).values * 100.0
                    if pct_mode
                    else vals / 60.0
                )
                ax.barh(y, vals, left=left, color=color, label=label)
                left += vals
            ax.set_yticks(y)
            ax.set_yticklabels(dd["label"], fontsize=6.3)
            if pct_mode:
                ax.set_xlabel("share of wall time (%)")
                ax.set_xlim(0, 100)
                ax.set_title("Replay: per-run 8-stage share (% of wall time)")
            else:
                ax.set_xlabel("minutes")
                ax.set_title("Replay: per-run 8-stage duration (absolute, minutes)")
            ax.legend(loc="lower right", fontsize=7.5)
            save(fig, name)
    return written


# ---------------------------------------------------------------------------
# README
# ---------------------------------------------------------------------------
def _md_table(headers: list[str], rows: list[list[Any]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join("" if v is None else str(v) for v in r) + " |")
    return "\n".join(out)


def write_readme(data: dict[str, Any], report_dir: Path, figures: list[str]) -> Path:
    ov = data["overall"]
    so = data["stage_overall"]
    mode = data["mode"]
    title_mode = "录制" if mode == "record" else "回放"
    rid = data["recording_id"]
    lines: list[str] = []
    lines.append(f"# {ov['runs']} 并发端到端{title_mode}数据分析（{rid}）")
    lines.append("")
    lines.append(f"- 模式：`{mode}`（uni-agent Gateway 边界，`gw_swe_eval_task`）")
    lines.append(f"- 运行窗口：{ov['run_window_iso'][0]} → {ov['run_window_iso'][1]}（UTC）")
    lines.append(f"- sandbox owner tag：`{ov.get('sandbox_tag') or ''}`")
    lines.append("")
    lines.append("## 0. 概况")
    lines.append("")
    lines.append(
        _md_table(
            ["指标", "值"],
            [
                ["run 总数", ov["runs"]],
                ["finished", ov["finished_runs"]],
                ["resolved", f"{ov['resolved_runs']} / {ov['runs']}"],
                ["exchanges 总数", ov["total_exchanges"]],
                ["incomplete exchanges", ov["incomplete_exchanges"]],
                ["retried exchanges", ov["retried_exchanges"]],
                [
                    "逐 run wall（s）mean / p50 / p95 / max",
                    f"{ov['wall_s'].get('mean')} / {ov['wall_s'].get('p50')} / {ov['wall_s'].get('p95')} / {ov['wall_s'].get('max')}",
                ],
                [
                    "逐 run 模型请求延迟 p50（s）mean / p95 / max",
                    f"{ov['model_latency_p50_s'].get('mean')} / {ov['model_latency_p50_s'].get('p95')} / {ov['model_latency_p50_s'].get('max')}",
                ],
                [
                    "eval 耗时（s）mean / p50 / p95 / max",
                    f"{ov['eval_s'].get('mean')} / {ov['eval_s'].get('p50')} / {ov['eval_s'].get('p95')} / {ov['eval_s'].get('max')}",
                ],
            ],
        )
    )
    if mode == "replay":
        lines.append("")
        lines.append(
            f"- 回放匹配：matched **{ov['matched_total']}** / total {ov['total_exchanges']}，misses {ov['misses_total']}，remaining {ov['remaining_total']}"
        )
    lines.append("")
    lines.append("## 1. 八个阶段耗时（8 段之和严格等于 wall）")
    lines.append("")
    rows = []
    if so["runs"]:
        for key, label, _ in STAGE_LABELS:
            rows.append(
                [
                    key,
                    label,
                    STAGE_SPAN.get(key, ""),
                    so["totals_s"][key],
                    f"{so['shares_pct'][key]:.2f}%",
                    so["per_run_mean_s"][key],
                    so["per_run_p50_s"][key],
                    so["per_run_max_s"][key],
                ]
            )
        rows.append(
            [
                "wall_s",
                "合计",
                "gateway run_task 开始 → 该 run gateway 结束（ended_at−started_at）",
                so["total_wall_s"],
                "100%",
                "",
                "",
                "",
            ]
        )
    lines.append(_md_table(["阶段", "说明", "起点 → 终点", "合计 (s)", "占比", "每 run mean", "p50", "max"], rows))
    lines.append("")
    lines.append(
        "口径：startup=run开始→create sandbox ok；boot=create ok→DSH首step/start；model=gateway Σ(upstream_done_at−upstream_started_at)；"
        "tool=DSH Σ(tool/result−tool/call)；framework_comm=DSH model−gateway model；dsh_overhead=DSH跨度−DSH模型−tool；eval=extra_info.eval.eval_execution_time；finalize=wall−其余7段。"
    )
    lines.append("")
    lines.append("各阶段耗时统计的起始点（起点/终点）：")
    lines.append("")
    for key, _label, _ in STAGE_LABELS:
        lines.append(f"- `{key}`：{STAGE_SPAN.get(key, '')}")
    lines.append("")
    lines.append("")
    lines.append("### 1.1 与同事（xiaoyiran/两节点手册）对齐的拉起/销毁口径")
    lines.append("")
    al_rows = []
    for key, label in (
        (
            "create_server_s",
            "create_server_s = server.log creating sandbox→sandbox launch completed（服务端纯 create）",
        ),
        ("launch_s", "launch_s = 沙箱 lifecycle started_at→DSH session.jsonl createdAt（沙箱创建完成→agent 会话开始）"),
        ("destroy_tail_s", "destroy_tail_s = DSH 最后事件→沙箱 lifecycle end/delete 完成（销毁尾部）"),
    ):
        st_ = ov.get(key) or {}
        al_rows.append(
            [
                label,
                st_.get("n", 0),
                st_.get("mean", ""),
                st_.get("p50", ""),
                st_.get("p95", ""),
                st_.get("max", ""),
            ]
        )
    lines.append(_md_table(["口径", "n", "mean", "p50", "p95", "max"], al_rows))
    lines.append("")
    lines.append("## 2. 资源占用（113 宿主采集，仅统计本任务 owner sandbox 的 guest / 并发数）")
    lines.append("")
    hm = ov["host_metrics"]
    if hm and hm.get("host_cpu_pct"):
        rows = []
        for key in (
            "host_cpu_pct",
            "host_mem_used_pct",
            "load1",
            "cg_cpu_cores",
            "fc_cpu_cores",
            "cg_mem_current_gb",
            "cg_mem_peak_gb",
            "fc_rss_gb",
            "fc_pss_gb",
            "fc_pss_rss_ratio",
            "sandbox_count",
            "swb_count",
            "slot_count",
            "cg_throttle_pct_delta",
            "cg_mem_events_oom_kill",
        ):
            s = hm.get(key) or {}
            if s:
                rows.append([key, s.get("mean"), s.get("p50"), s.get("p95"), s.get("max")])
        lines.append(_md_table(["指标", "mean", "p50", "p95", "max"], rows))
    else:
        lines.append("（本次运行未提供 113 host collector 指标数据）")
    lines.append("")
    lines.append(
        f"- 本任务声明分配：{ov['declared']['sandboxes']} 个沙箱，{ov['declared']['allocated_vcpu']} vCPU / {ov['declared']['allocated_mem_mb']} MB；"
        f"per-sandbox guest 峰值 CPU mean {ov['per_sandbox']['guest_cpu_max'].get('mean')}%、内存峰值 mean {ov['per_sandbox']['guest_mem_max_gb'].get('mean')} GB"
    )
    lines.append("")
    lines.append("## 3. 图表")
    lines.append("")
    for f in figures:
        lines.append(f"- `figures/{f}`")
    lines.append("")
    lines.append("## 4. 目录")
    lines.append("")
    lines.append("```")
    lines.append(f"{report_dir.name}/")
    lines.append("├── README.md")
    lines.append(
        "├── data/      # runs_summary/stage_durations/overall_summary/host_timeseries/swb_guest_timeseries/per_sandbox_summary/tool_*/..."
    )
    lines.append("└── figures/   # 01,02,03,06,07,09,13,16,17,18,20,21 等")
    lines.append("```")
    lines.append("")
    if data.get("compare_stage"):
        lines.append("## 5. 与录制对比")
        lines.append("")
        rows = []
        for c in data["compare_stage"]:
            rows.append(
                [
                    c["stage"],
                    c["record_s"],
                    c["replay_s"],
                    f"{c['record_share_pct']:.2f}%",
                    f"{c['replay_share_pct']:.2f}%",
                    c["record_mean_s"],
                    c["replay_mean_s"],
                ]
            )
        lines.append(
            _md_table(["阶段", "录制合计 (s)", "回放合计 (s)", "录制占比", "回放占比", "录制 mean", "回放 mean"], rows)
        )
        lines.append("")
        if data.get("compare_runs"):
            ratios = [x["wall_ratio"] for x in data["compare_runs"] if isinstance(x.get("wall_ratio"), (int, float))]
            if ratios:
                lines.append(
                    f"- 逐 run wall_ratio（回放/录制）：mean {round(statistics.mean(ratios), 4)}，p50 {round(statistics.median(ratios), 4)}，min {min(ratios):.4f}，max {max(ratios):.4f}"
                )
            same_r = sum(1 for x in data["compare_runs"] if x["reward_match"])
            same_f = sum(1 for x in data["compare_runs"] if x["finished_match"])
            lines.append(
                f"- reward 一致 {same_r}/{len(data['compare_runs'])}，finished 一致 {same_f}/{len(data['compare_runs'])}"
            )
        lines.append("")
    lines.append("## 6. 逐 run 结果")
    lines.append("")
    rr = data["run_rows"]
    rows = []
    for x in rr:
        rows.append(
            [
                x["run_id"],
                x["reward"],
                x["finished"],
                x["resolved"],
                x["exit_code"],
                x["exchanges"],
                x["wall_s"],
                x["startup_s"],
                x["boot_s"],
                x["model_s"],
                x["tool_s"],
                x["dsh_overhead_s"],
                x["eval_s"],
                x["finalize_s"],
                x.get("create_server_s", ""),
                x.get("launch_s", ""),
                x.get("destroy_tail_s", ""),
            ]
        )
    lines.append(
        _md_table(
            [
                "run_id",
                "reward",
                "finished",
                "resolved",
                "rc",
                "exch",
                "wall_s",
                "startup",
                "boot",
                "model",
                "tool",
                "dsh_ovh",
                "eval",
                "finalize",
                "create_srv",
                "launch",
                "destroy_tail",
            ],
            rows,
        )
    )
    lines.append("")
    path = report_dir / "README.md"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def generate_report(
    *,
    mode: str,
    recording_id: str,
    recordings_dir: Path,
    log_root: Path,
    metrics_dir: Path,
    report_dir: Path,
    outcomes: list[Any],
    sandbox_tag: str | None = None,
    replay_report: dict[str, Any] | None = None,
    recording_for_replay: Path | None = None,
    host_metrics_dir: Path | None = None,
) -> Path:
    """Compute data, draw charts and write README under ``report_dir``."""
    report_dir = Path(report_dir)
    data = analyze(
        mode=mode,
        recording_id=recording_id,
        recordings_dir=Path(recordings_dir),
        log_root=Path(log_root),
        metrics_dir=Path(metrics_dir),
        outcomes=list(outcomes),
        sandbox_tag=sandbox_tag,
        replay_report=replay_report,
        recording_for_replay=recording_for_replay,
    )
    if host_metrics_dir is not None and Path(host_metrics_dir).is_dir() and not data["has_metrics"]:
        # Use the 113 collector directory for host/guest tables when the runner
        # collected its own metrics on a different host (no /proc there).
        data["metrics_dir"] = str(Path(host_metrics_dir))
        data["has_metrics"] = bool(
            (Path(host_metrics_dir) / "resources.jsonl").is_file()
            and _load_jsonl(Path(host_metrics_dir) / "resources.jsonl")
        )
    _write_report(data, report_dir, recording_for_replay=recording_for_replay, host_metrics_dir=host_metrics_dir)
    return report_dir / "README.md"
