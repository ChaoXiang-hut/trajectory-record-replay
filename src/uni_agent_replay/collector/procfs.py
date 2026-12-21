"""Pure /proc parsers for the system metrics collector.

Every parser takes file *content*, so tests feed fixtures and the sampler
reads the real files. Linux-only by nature; the sampler degrades gracefully
when /proc is absent.
"""

from __future__ import annotations

from collections.abc import Mapping

_CPU_KEYS = ("user", "nice", "system", "idle", "iowait", "irq", "softirq", "steal", "guest", "guest_nice")

_MEM_KEYS = (
    "MemTotal",
    "MemFree",
    "MemAvailable",
    "Buffers",
    "Cached",
    "SwapTotal",
    "SwapFree",
    "Dirty",
    "Writeback",
    "SReclaimable",
    "Shmem",
)

_SELF_STATUS_KEYS = ("VmRSS", "VmHWM", "Threads")


def parse_cpu_stat(content: str) -> dict[str, int]:
    """Aggregate ``cpu`` line tick counters from /proc/stat."""
    for line in content.splitlines():
        parts = line.split()
        if parts and parts[0] == "cpu":
            values = [int(value) for value in parts[1 : 1 + len(_CPU_KEYS)]]
            values += [0] * (len(_CPU_KEYS) - len(values))
            return dict(zip(_CPU_KEYS, values, strict=False))
    raise ValueError("no aggregate 'cpu' line in /proc/stat content")


def cpu_percent(prev: Mapping[str, int], cur: Mapping[str, int]) -> dict[str, float]:
    """CPU time percentages between two /proc/stat snapshots.

    ``total`` is the busy share (everything except idle and iowait).
    """
    deltas = {key: max(0, cur.get(key, 0) - prev.get(key, 0)) for key in _CPU_KEYS}
    total = sum(deltas.values())
    if total <= 0:
        return {key: 0.0 for key in _CPU_KEYS} | {"total": 0.0}
    out = {key: round(value / total * 100.0, 2) for key, value in deltas.items()}
    out["total"] = round(100.0 - out["idle"] - out["iowait"], 2)
    return out


def parse_meminfo(content: str) -> dict[str, float]:
    """Selected /proc/meminfo values in MiB (keys suffixed ``_mib``)."""
    out: dict[str, float] = {}
    for line in content.splitlines():
        name, sep, rest = line.partition(":")
        if not sep:
            continue
        key = name.strip()
        if key in _MEM_KEYS:
            out[key + "_mib"] = round(int(rest.split()[0]) / 1024.0, 2)
    return out


def parse_self_status(content: str) -> dict[str, float]:
    """Runner-process RSS / peak RSS (MiB) and thread count from /proc/self/status."""
    out: dict[str, float] = {}
    for line in content.splitlines():
        name, sep, rest = line.partition(":")
        if not sep:
            continue
        key = name.strip()
        if key in _SELF_STATUS_KEYS:
            if key == "Threads":
                out["threads"] = int(rest.split()[0])
            else:
                out[key.lower() + "_mib"] = round(int(rest.split()[0]) / 1024.0, 2)
    return out


def parse_loadavg(content: str) -> dict[str, float]:
    parts = content.split()
    if len(parts) < 5:
        raise ValueError("malformed /proc/loadavg content")
    running, total = parts[3].split("/")
    return {
        "load1": float(parts[0]),
        "load5": float(parts[1]),
        "load15": float(parts[2]),
        "procs_running": int(running),
        "procs_total": int(total),
    }


def parse_net_dev(content: str) -> dict[str, dict[str, int]]:
    """Per-interface rx/tx byte counters from /proc/net/dev (loopback excluded)."""
    out: dict[str, dict[str, int]] = {}
    for line in content.splitlines():
        name, sep, rest = line.partition(":")
        if not sep:
            continue
        name = name.strip()
        if name == "lo":
            continue
        fields = rest.split()
        if len(fields) < 16:
            continue
        out[name] = {"rx_bytes": int(fields[0]), "tx_bytes": int(fields[8])}
    return out


_SECTOR_BYTES = 512


def parse_diskstats(content: str, devices: frozenset[str] | None = None) -> dict[str, dict[str, int]]:
    """Per-device counters from /proc/diskstats, whole devices only.

    ``devices`` is the set of whole block devices (from ``/sys/block``); when
    given, partitions and virtual devices are filtered out so rates are not
    double-counted. Fields: reads/writes completed and sectors read/written.
    """
    out: dict[str, dict[str, int]] = {}
    for line in content.splitlines():
        parts = line.split()
        if len(parts) < 14:
            continue
        name = parts[2]
        if devices is not None and name not in devices:
            continue
        out[name] = {
            "reads_completed": int(parts[3]),
            "sectors_read": int(parts[5]) * _SECTOR_BYTES,
            "writes_completed": int(parts[7]),
            "sectors_written": int(parts[9]) * _SECTOR_BYTES,
        }
    return out


def rate(prev: float, cur: float, interval_s: float) -> float:
    """Per-second rate between two monotone counters."""
    if interval_s <= 0:
        return 0.0
    return max(0.0, (cur - prev) / interval_s)


# ---------------------------------------------------------------------------
# Pressure stall information (/proc/pressure/{cpu,memory,io})
# ---------------------------------------------------------------------------
def parse_pressure(content: str) -> dict[str, float]:
    """Parse one PSI file: ``some``/``full`` lines with avg10/60/300 and total."""
    out: dict[str, float] = {}
    for line in content.splitlines():
        parts = line.split()
        if not parts or parts[0] not in ("some", "full"):
            continue
        kind = parts[0]
        for item in parts[1:]:
            if "=" not in item:
                continue
            key, value = item.split("=", 1)
            try:
                out[f"{kind}_{key}"] = float(value)
            except ValueError:
                continue
    return out


def parse_vmstat(content: str) -> dict[str, int]:
    """Selected cumulative counters from /proc/vmstat (OOM / page faults)."""
    wanted = ("oom_kill", "compact_stall", "pgmajfault", "pgfault", "nr_free_pages", "nr_zone_inactive_anon")
    out: dict[str, int] = {}
    for line in content.splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0] in wanted:
            try:
                out[parts[0]] = int(parts[1])
            except ValueError:
                continue
    return out
