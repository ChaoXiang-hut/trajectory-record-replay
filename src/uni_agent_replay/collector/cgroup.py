"""AgentEnv resource probes for oversubscription experiments.

Complements the host `/proc` sampler with the sandbox-side signals that reveal
whether CPU / memory oversubscription is still safe:

  * AgentEnv parent cgroup (default ``/sys/fs/cgroup/aenv``): ``cpu.max``,
    ``cpu.stat`` (throttle counters), ``memory.current/peak/max``,
    ``memory.swap.current``, ``memory.events`` (oom / oom_kill) and
    ``memory.stat`` (anon / file / shmem ...).
  * Per-Firecracker-slot sub-cgroups (``firecracker-slot-*``): CPU usage,
    throttling, memory current/peak and OOM counters per sandbox slot.
  * Firecracker processes: RSS / PSS / CPU jiffies (PSS/RSS ratio shows how
    much memory is actually shared across sandboxes via CoW).
  * AgentEnv HTTP API: running sandbox inventory (alias, cpuCount, memoryMB,
    startedAt/endAt) plus guest metrics (``/sandboxes/metrics``: cpuUsedPct,
    memUsed, memTotal, memCache, diskUsed), from which the declared
    oversubscription ratio (allocated vCPU / memory vs capacity) and per
    sandbox lifetimes are derived.

All filesystem readers take explicit paths/content so they are fixture-testable
without a real cgroup hierarchy or AgentEnv deployment.
"""

from __future__ import annotations

import glob
import json
import os
import ssl
import urllib.parse
import urllib.request
from collections.abc import Mapping
from typing import Any

DEFAULT_CGROUP_BASE = "/sys/fs/cgroup/aenv"
DEFAULT_AENV_API_URL = "http://127.0.0.1:8000"
_SECRET_ENV_VARS = (
    "AGENTENV_API_KEY",
    "AENV_API_KEY",
    "E2B_API_KEY",
    "AGENTENV_API_URL",
    "AENV_API_URL",
    "E2B_API_URL",
)

_CPU_STAT_KEYS = ("usage_usec", "user_usec", "system_usec", "nr_periods", "nr_throttled", "throttled_usec")
_MEM_EVENT_KEYS = ("low", "high", "max", "oom", "oom_mark", "oom_kill", "oom_group_kill")
_MEM_STAT_KEYS = (
    "anon",
    "file",
    "kernel",
    "shmem",
    "file_mapped",
    "file_dirty",
    "file_writeback",
    "anon_thp",
    "inactive_anon",
    "active_anon",
    "inactive_file",
    "active_file",
    "kernel_stack",
    "pagetables",
    "slab",
    "slab_reclaimable",
    "slab_unreclaimable",
)


# ---------------------------------------------------------------------------
# pure parsers (fixture-testable)
# ---------------------------------------------------------------------------
def parse_kv_int(content: str) -> dict[str, int]:
    """Parse ``key value`` lines (cpu.stat, memory.stat, memory.events)."""
    out: dict[str, int] = {}
    for line in content.splitlines():
        parts = line.split()
        if len(parts) >= 2:
            try:
                out[parts[0]] = int(parts[1])
            except ValueError:
                continue
    return out


def parse_cpu_max(content: str) -> dict[str, Any]:
    """Parse a cgroup v2 ``cpu.max`` line (``quota period`` / ``max period``)."""
    fallback: dict[str, Any] = {"quota_us": None, "period_us": None, "cores": None}
    parts = (content or "").split()
    if len(parts) != 2:
        return fallback
    quota_s, period_s = parts
    try:
        period = int(period_s)
    except ValueError:
        return fallback
    if quota_s == "max":
        return {"quota_us": None, "period_us": period, "cores": None}
    try:
        quota = int(quota_s)
    except ValueError:
        return fallback
    return {"quota_us": quota, "period_us": period, "cores": round(quota / period, 3) if period else None}


def parse_limit(content: str) -> int | None:
    """Parse a cgroup v2 ``memory.max`` / ``memory.high`` integer (``max`` -> None)."""
    text = (content or "").strip()
    if not text or text == "max":
        return None
    try:
        return int(text)
    except ValueError:
        return None


def parse_cgroup_stat(
    *,
    cpu_stat: str = "",
    cpu_max: str = "",
    memory_current: str = "",
    memory_peak: str = "",
    memory_max: str = "",
    memory_high: str = "",
    swap_current: str = "",
    memory_events: str = "",
    memory_stat: str = "",
    prev_cpu_stat: dict[str, int] | None = None,
    interval_s: float | None = None,
) -> dict[str, Any]:
    """Assemble one cgroup sample dict from raw file contents.

    When ``prev_cpu_stat`` + ``interval_s`` are given, derive the CPU cores used
    and the throttle share over the interval.
    """
    cpu = parse_kv_int(cpu_stat)
    events = parse_kv_int(memory_events)
    mem_stat = parse_kv_int(memory_stat)
    out: dict[str, Any] = {
        "cpu_max": parse_cpu_max(cpu_max),
        "cpu_stat": {k: cpu[k] for k in _CPU_STAT_KEYS if k in cpu},
        "memory_current_bytes": parse_limit(memory_current),
        "memory_peak_bytes": parse_limit(memory_peak),
        "memory_max_bytes": parse_limit(memory_max),
        "memory_high_bytes": parse_limit(memory_high),
        "swap_current_bytes": parse_limit(swap_current),
        "memory_events": {k: events[k] for k in _MEM_EVENT_KEYS if k in events},
        "memory_stat": {k: mem_stat[k] for k in _MEM_STAT_KEYS if k in mem_stat},
    }
    if prev_cpu_stat and cpu and interval_s and interval_s > 0:
        du = cpu.get("usage_usec", 0) - prev_cpu_stat.get("usage_usec", 0)
        out["cpu_cores"] = round(max(0, du) / 1e6 / interval_s, 3)
        d_periods = cpu.get("nr_periods", 0) - prev_cpu_stat.get("nr_periods", 0)
        d_throttled = cpu.get("nr_throttled", 0) - prev_cpu_stat.get("nr_throttled", 0)
        out["nr_periods_delta"] = max(0, d_periods)
        out["nr_throttled_delta"] = max(0, d_throttled)
        out["throttled_usec_delta"] = max(0, cpu.get("throttled_usec", 0) - prev_cpu_stat.get("throttled_usec", 0))
        out["throttle_pct_delta"] = round(100.0 * max(0, d_throttled) / d_periods, 2) if d_periods > 0 else 0.0
        if "oom_kill" in events and "oom_kill" in (memory_events or ""):
            out["memory_events_oom_kill"] = events.get("oom_kill", 0)
    return out


# ---------------------------------------------------------------------------
# filesystem readers
# ---------------------------------------------------------------------------
def _read(path: str) -> str:
    try:
        with open(path, errors="replace") as fh:
            return fh.read()
    except OSError:
        return ""


def read_cgroup_dir(base: str, prev: dict[str, Any] | None, interval_s: float) -> dict[str, Any]:
    """Sample one cgroup directory; returns the parsed stat (no IO on failure)."""
    raw = {
        "cpu_stat": _read(os.path.join(base, "cpu.stat")),
        "cpu_max": _read(os.path.join(base, "cpu.max")),
        "memory_current": _read(os.path.join(base, "memory.current")),
        "memory_peak": _read(os.path.join(base, "memory.peak")),
        "memory_max": _read(os.path.join(base, "memory.max")),
        "memory_high": _read(os.path.join(base, "memory.high")),
        "swap_current": _read(os.path.join(base, "memory.swap.current")),
        "memory_events": _read(os.path.join(base, "memory.events")),
        "memory_stat": _read(os.path.join(base, "memory.stat")),
    }
    if not any(raw.values()):
        return {}
    prev_cpu = None
    if prev:
        prev_cpu = prev.get("cpu_stat") or prev.get("_cpu_stat")
    return parse_cgroup_stat(**raw, prev_cpu_stat=prev_cpu, interval_s=interval_s)


def read_slot_cgroups(base: str) -> list[dict[str, Any]]:
    """Read every active ``firecracker-slot-*`` sub-cgroup under ``base``."""
    slots: list[dict[str, Any]] = []
    for path in sorted(glob.glob(os.path.join(base, "firecracker-slot-*"))):
        procs_text = _read(os.path.join(path, "cgroup.procs"))
        procs = [int(x) for x in procs_text.split() if x.isdigit()]
        if not procs:
            continue
        cpu = parse_kv_int(_read(os.path.join(path, "cpu.stat")))
        events = parse_kv_int(_read(os.path.join(path, "memory.events")))
        mem_stat = parse_kv_int(_read(os.path.join(path, "memory.stat")))
        slots.append(
            {
                "slot": os.path.basename(path),
                "pid_count": len(procs),
                "cpu_stat": {k: cpu[k] for k in _CPU_STAT_KEYS if k in cpu},
                "memory_current_bytes": parse_limit(_read(os.path.join(path, "memory.current"))),
                "memory_peak_bytes": parse_limit(_read(os.path.join(path, "memory.peak"))),
                "memory_max_bytes": parse_limit(_read(os.path.join(path, "memory.max"))),
                "swap_current_bytes": parse_limit(_read(os.path.join(path, "memory.swap.current"))),
                "memory_events": {k: events[k] for k in _MEM_EVENT_KEYS if k in events},
                "memory_stat": {k: mem_stat[k] for k in ("anon", "file", "shmem") if k in mem_stat},
            }
        )
    return slots


def read_firecracker_procs(proc_root: str = "/proc") -> list[dict[str, Any]]:
    """RSS / PSS / CPU jiffies of every Firecracker process (sandbox VMM)."""
    out: list[dict[str, Any]] = []
    for path in sorted(glob.glob(os.path.join(proc_root, "[0-9]*", "comm"))):
        try:
            with open(path, errors="replace") as fh:
                if fh.read().strip() != "firecracker":
                    continue
            pid = int(path.split(os.sep)[-2])
        except (OSError, ValueError):
            continue
        rss_kb = pss_kb = 0
        status = _read(os.path.join(proc_root, str(pid), "status"))
        for line in status.splitlines():
            if line.startswith("VmRSS:"):
                try:
                    rss_kb = int(line.split()[1])
                except (IndexError, ValueError):
                    pass
        smaps = _read(os.path.join(proc_root, str(pid), "smaps_rollup"))
        for line in smaps.splitlines():
            if line.startswith("Pss:"):
                try:
                    pss_kb = int(line.split()[1])
                except (IndexError, ValueError):
                    pass
        jiffies = None
        stat = _read(os.path.join(proc_root, str(pid), "stat"))
        try:
            rest = stat.rsplit(")", 1)[1].split()
            jiffies = int(rest[11]) + int(rest[12])
        except (IndexError, ValueError):
            pass
        cgroup = _read(os.path.join(proc_root, str(pid), "cgroup"))
        slot = cgroup.strip().rsplit("/", 1)[-1].rsplit(":", 1)[-1].strip() if cgroup else ""
        out.append(
            {"pid": pid, "slot": slot, "rss_bytes": rss_kb * 1024, "pss_bytes": pss_kb * 1024, "cpu_jiffies": jiffies}
        )
    return out


def summarize_fc_procs(
    procs: list[dict[str, Any]],
    *,
    prev_jiffies: dict[int, int] | None = None,
    interval_s: float | None = None,
    clk_tck: float | None = None,
) -> tuple[dict[str, Any], dict[int, int]]:
    """Aggregate Firecracker process samples into the fc row + next jiffy map."""
    rss = sum(p.get("rss_bytes", 0) for p in procs)
    pss = sum(p.get("pss_bytes", 0) for p in procs)
    cur_j = {p["pid"]: p["cpu_jiffies"] for p in procs if p.get("cpu_jiffies") is not None}
    cores = 0.0
    if prev_jiffies and interval_s and interval_s > 0 and clk_tck:
        delta = sum(max(0, j - prev_jiffies.get(pid, j)) for pid, j in cur_j.items())
        cores = round(delta / clk_tck / interval_s, 3)
    return {
        "count": len(procs),
        "rss_bytes": rss,
        "pss_bytes": pss,
        "cpu_cores": cores,
        "pss_to_rss_ratio": round(pss / rss, 3) if rss else None,
    }, cur_j


# ---------------------------------------------------------------------------
# AgentEnv HTTP API (inventory + guest metrics)
# ---------------------------------------------------------------------------
def default_api_key(env: Mapping[str, str] | None = None) -> str | None:
    env: Mapping[str, str] = os.environ if env is None else env
    for name in ("AGENTENV_API_KEY", "AENV_API_KEY", "E2B_API_KEY"):
        value = env.get(name)
        if value:
            return value
    return None


def default_api_url(env: Mapping[str, str] | None = None) -> str:
    env: Mapping[str, str] = os.environ if env is None else env
    for name in ("AGENTENV_API_URL", "AENV_API_URL", "E2B_API_URL"):
        value = env.get(name)
        if value:
            return value.rstrip("/")
    return DEFAULT_AENV_API_URL


def _sandbox_list(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, list):
        return [x for x in data if isinstance(x, dict)]
    if isinstance(data, dict):
        items = data.get("sandboxes")
        if isinstance(items, list):
            return [x for x in items if isinstance(x, dict)]
        if isinstance(items, dict):
            return [v for v in items.values() if isinstance(v, dict)]
    return []


SANDBOX_TAG_KEY = "uni_replay_tag"


def sandbox_owner_tag(sandbox: dict[str, Any]) -> str | None:
    """Owner tag carried in ``metadata.uni_replay_tag`` (None for foreign sandboxes)."""
    metadata = sandbox.get("metadata")
    if isinstance(metadata, dict):
        value = metadata.get(SANDBOX_TAG_KEY)
        if isinstance(value, str) and value:
            return value
    return None


class AenvApi:
    """Minimal stdlib client for AgentEnv inventory and guest metrics."""

    def __init__(
        self,
        base_url: str | None = None,
        api_key: str | None = None,
        *,
        timeout: float = 3.0,
        ca_file: str | None = None,
    ) -> None:
        self.base_url = (base_url or default_api_url()).rstrip("/")
        self.api_key = api_key or default_api_key()
        self.timeout = timeout
        self._ctx: ssl.SSLContext | None = None
        if self.base_url.startswith("https://"):
            if ca_file and os.path.exists(ca_file):
                self._ctx = ssl.create_default_context(cafile=ca_file)
            else:
                self._ctx = ssl.create_default_context()
                self._ctx.check_hostname = False
                self._ctx.verify_mode = ssl.CERT_NONE

    def _get(self, path: str) -> Any:
        url = self.base_url + path
        headers = {"X-API-Key": self.api_key} if self.api_key else {}
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=self.timeout, context=self._ctx) as resp:
            return json.loads(resp.read())

    def sandboxes(self, limit: int = 100) -> list[dict[str, Any]]:
        """Running/recent sandbox inventory (``/sandboxes``, all pages).

        AgentEnv ignores ``limit`` on the v1 route and caps pages at 100 on
        ``/v2/sandboxes``, so try the uncapped route first and fall back to
        paging the capped one.
        """
        try:
            data = self._get("/sandboxes")
            items = _sandbox_list(data)
            if items:
                return items
        except Exception:
            pass
        out: list[dict[str, Any]] = []
        page_size = max(1, min(int(limit), 100))
        for page in range(1, 51):
            try:
                data = self._get(f"/v2/sandboxes?limit={page_size}&page={page}")
            except Exception:
                break
            items = _sandbox_list(data)
            if not items:
                break
            out.extend(items)
            if len(items) < page_size:
                break
            if page == 1 and len(items) >= page_size:
                # Two pages can repeat the same page; stop when a page adds nothing.
                seen = {x.get("sandboxID") or x.get("sandbox_id") for x in out}
                if len(seen) < len(items):
                    break
        return out

    def guest_metrics(self, sandbox_ids: list[str]) -> dict[str, Any]:
        """Per-sandbox guest CPU/memory/disk metrics (``/sandboxes/metrics``)."""
        out: dict[str, Any] = {}
        for start in range(0, len(sandbox_ids), 100):
            chunk = sandbox_ids[start : start + 100]
            qs = urllib.parse.urlencode({"sandbox_ids": ",".join(chunk)})
            try:
                payload = self._get(f"/sandboxes/metrics?{qs}")
            except Exception:
                continue
            if isinstance(payload, dict) and isinstance(payload.get("sandboxes"), dict):
                out.update(payload["sandboxes"])
        return out


def summarize_sandboxes(
    sandboxes: list[dict[str, Any]],
    guest: dict[str, Any],
    *,
    cpu_capacity_cores: float | None,
    mem_capacity_bytes: float | None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Derive running count, allocated vCPU/memory and oversubscription ratios."""
    running = [s for s in sandboxes if str(s.get("state", "")).lower().endswith("running")]
    vcpu = 0
    mem_mb = 0
    rows = []
    for s in running:
        try:
            vcpu += int(s.get("cpuCount") or s.get("cpu_count") or 0)
        except (TypeError, ValueError):
            pass
        try:
            mem_mb += int(s.get("memoryMB") or s.get("memory_mb") or 0)
        except (TypeError, ValueError):
            pass
        sid = s.get("sandboxID") or s.get("sandbox_id")
        rows.append(
            {
                "sandbox_id": sid,
                "alias": s.get("alias") or s.get("templateID") or s.get("template_id"),
                "owner_tag": sandbox_owner_tag(s),
                "state": s.get("state"),
                "cpu_count": s.get("cpuCount") or s.get("cpu_count"),
                "memory_mb": s.get("memoryMB") or s.get("memory_mb"),
                "started_at": s.get("startedAt"),
                "end_at": s.get("endAt"),
                "guest": guest.get(sid),
            }
        )
    alloc_mem_bytes = mem_mb * 1024 * 1024
    out: dict[str, Any] = {
        "sandbox_count": len(running),
        "allocated_vcpu": vcpu,
        "allocated_mem_mb": mem_mb,
        "oversub": {
            "cpu_ratio": round(vcpu / cpu_capacity_cores, 3) if cpu_capacity_cores else None,
            "mem_declared_ratio": round(alloc_mem_bytes / mem_capacity_bytes, 3) if mem_capacity_bytes else None,
        },
    }
    return out, rows


def guest_row(sandbox: dict[str, Any], guest_for_sid: dict[str, Any] | None) -> dict[str, Any]:
    """Flatten one sandbox + guest metric record into a per-sandbox JSONL row."""
    g = guest_for_sid or {}
    return {
        "sandbox_id": sandbox.get("sandbox_id"),
        "alias": sandbox.get("alias"),
        "state": sandbox.get("state"),
        "cpu_count": sandbox.get("cpu_count"),
        "memory_mb": sandbox.get("memory_mb"),
        "started_at": sandbox.get("started_at"),
        "end_at": sandbox.get("end_at"),
        "guest_cpu_used_pct": g.get("cpuUsedPct"),
        "guest_mem_used_bytes": g.get("memUsed"),
        "guest_mem_total_bytes": g.get("memTotal"),
        "guest_mem_cache_bytes": g.get("memCache"),
        "guest_disk_used_bytes": g.get("diskUsed"),
        "guest_disk_total_bytes": g.get("diskTotal"),
    }


def read_numastat(sysfs_root: str = "/sys") -> dict[str, Any]:
    """Per-NUMA-node memory usage from ``node*/meminfo`` (bytes).

    SuperPoD remote memory shows up as another NUMA node's MemUsed growing
    while the local node stays flat.
    """
    nodes: dict[str, dict[str, int]] = {}
    for path in sorted(glob.glob(os.path.join(sysfs_root, "devices", "system", "node", "node[0-9]*", "meminfo"))):
        node = os.path.basename(os.path.dirname(path))
        info = parse_kv_int(_read(path))
        nodes[node] = {k: v * 1024 for k, v in info.items() if k in ("MemTotal", "MemFree", "MemUsed")}
    return {"nodes": nodes}


class ResourceProbe:
    """Stateful probe: cgroup + slots + firecracker + AgentEnv API + NUMA."""

    def __init__(
        self,
        *,
        cgroup_base: str | None = DEFAULT_CGROUP_BASE,
        api: AenvApi | None = None,
        proc_root: str = "/proc",
        sysfs_root: str = "/sys",
        include_slots: bool = True,
        include_fc: bool = True,
        clk_tck: float | None = None,
        owner_tag: str | None = None,
    ) -> None:
        self.cgroup_base = cgroup_base
        self.api = api
        self.proc_root = proc_root
        self.sysfs_root = sysfs_root
        self.include_slots = include_slots
        self.include_fc = include_fc
        #: When set, sandbox inventory / guest metrics / oversubscription are
        #: restricted to sandboxes whose ``metadata.uni_replay_tag`` matches.
        #: Host-wide cgroup / firecracker counters stay host-wide (they cannot
        #: be split per sandbox on AgentEnv).
        self.owner_tag = owner_tag
        self.clk_tck = clk_tck if clk_tck is not None else float(os.sysconf("SC_CLK_TCK"))
        self._prev_cgroup: dict[str, Any] | None = None
        self._prev_fc_jiffies: dict[int, int] = {}
        self._prev_slot_usec: dict[str, int] = {}
        self._sandbox_seen: dict[str, dict[str, Any]] = {}
        self._last_api_ok: bool | None = None

    def cgroup_available(self) -> bool:
        return bool(self.cgroup_base and os.path.isdir(self.cgroup_base))

    def sample(self, ts: float, interval_s: float) -> dict[str, Any]:
        """Take one resource sample (blocking; call via ``asyncio.to_thread``)."""
        out: dict[str, Any] = {}
        cg_base = self.cgroup_base
        if cg_base and os.path.isdir(cg_base):
            cg = read_cgroup_dir(cg_base, self._prev_cgroup, interval_s)
            if cg:
                self._prev_cgroup = cg
                out["cgroup"] = cg
        if self.include_slots and cg_base and os.path.isdir(cg_base):
            slots = read_slot_cgroups(cg_base)
            slot_cores: dict[str, float] = {}
            slot_throttled: dict[str, int] = {}
            for s in slots:
                stat = s.get("cpu_stat") or {}
                cur = stat.get("usage_usec")
                prev = self._prev_slot_usec.get(s["slot"])
                if prev is not None and cur is not None and interval_s > 0:
                    slot_cores[s["slot"]] = round(max(0, cur - prev) / 1e6 / interval_s, 3)
                if cur is not None:
                    self._prev_slot_usec[s["slot"]] = cur
                slot_throttled[s["slot"]] = stat.get("nr_throttled", 0)
            out["slot_count"] = len(slots)
            out["slot_cpu_cores_sum"] = round(sum(slot_cores.values()), 3)
            out["slots"] = [
                {
                    **{k: v for k, v in s.items() if k != "cpu_stat"},
                    "cpu_cores": slot_cores.get(s["slot"]),
                    "cpu_nr_throttled": (s.get("cpu_stat") or {}).get("nr_throttled"),
                    "cpu_throttled_usec": (s.get("cpu_stat") or {}).get("throttled_usec"),
                    "cpu_nr_periods": (s.get("cpu_stat") or {}).get("nr_periods"),
                }
                for s in slots
            ]
        if self.include_fc:
            fc_procs = read_firecracker_procs(self.proc_root)
            fc, next_jiffies = summarize_fc_procs(
                fc_procs, prev_jiffies=self._prev_fc_jiffies, interval_s=interval_s, clk_tck=self.clk_tck
            )
            self._prev_fc_jiffies = next_jiffies
            out["fc"] = fc
        if self.api is not None and self.api.api_key:
            sandboxes = self.api.sandboxes()
            self._last_api_ok = bool(sandboxes) or self._last_api_ok
            all_running = [s for s in sandboxes if str(s.get("state", "")).lower().endswith("running")]
            if self.owner_tag:
                mine = [s for s in all_running if sandbox_owner_tag(s) == self.owner_tag]
            else:
                mine = all_running
            sids = [s.get("sandboxID") or s.get("sandbox_id") for s in mine]
            sids = [i for i in sids if i]
            guest = self.api.guest_metrics(sids) if sids else {}
            cg = out.get("cgroup") or {}
            cpu_cap = (cg.get("cpu_max") or {}).get("cores")
            mem_cap = cg.get("memory_max_bytes")
            out["sandbox_count_all"] = len(all_running)
            out["sandbox_owner_tag"] = self.owner_tag
            summary, rows = summarize_sandboxes(mine, guest, cpu_capacity_cores=cpu_cap, mem_capacity_bytes=mem_cap)
            out["sandbox_count"] = summary["sandbox_count"]
            out["allocated_vcpu"] = summary["allocated_vcpu"]
            out["allocated_mem_mb"] = summary["allocated_mem_mb"]
            out["oversub"] = summary["oversub"]
            out["sandbox_rows"] = rows
            for r in rows:
                sid = r.get("sandbox_id")
                if not isinstance(sid, str) or not sid:
                    continue
                seen = self._sandbox_seen.setdefault(
                    sid,
                    {
                        "first_seen": ts,
                        "alias": r.get("alias"),
                        "cpu_count": r.get("cpu_count"),
                        "memory_mb": r.get("memory_mb"),
                    },
                )
                seen["last_seen"] = ts
                g = r.get("guest") or {}
                series = seen.setdefault("guest_cpu", [])
                if isinstance(g.get("cpuUsedPct"), (int, float)):
                    series.append(g["cpuUsedPct"])
                mem_series = seen.setdefault("guest_mem", [])
                if isinstance(g.get("memUsed"), (int, float)):
                    mem_series.append(g["memUsed"])
        numa = read_numastat(self.sysfs_root)
        if numa.get("nodes"):
            out["numa"] = numa
        return out

    def sandbox_lifetimes(self) -> list[dict[str, Any]]:
        out = []
        for sid, v in self._sandbox_seen.items():
            last = v.get("last_seen", v["first_seen"])
            out.append(
                {
                    "sandbox_id": sid,
                    "alias": v.get("alias"),
                    "cpu_count": v.get("cpu_count"),
                    "memory_mb": v.get("memory_mb"),
                    "first_seen_ts": v["first_seen"],
                    "last_seen_ts": last,
                    "lifetime_s": round(last - v["first_seen"], 2),
                    "guest_cpu_mean": _mean(v.get("guest_cpu")),
                    "guest_cpu_max": max(v.get("guest_cpu") or []) if v.get("guest_cpu") else None,
                    "guest_mem_max": max(v.get("guest_mem") or []) if v.get("guest_mem") else None,
                }
            )
        return out


def _mean(values: list[float] | None) -> float | None:
    vals = [v for v in (values or []) if isinstance(v, (int, float))]
    return round(sum(vals) / len(vals), 3) if vals else None
