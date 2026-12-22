"""Background system-metrics sampler for record and replay runs."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Any

from . import procfs
from .cgroup import ResourceProbe
from .procfs import (
    parse_cpu_stat,
    parse_diskstats,
    parse_loadavg,
    parse_meminfo,
    parse_net_dev,
    parse_pressure,
    parse_self_status,
    parse_vmstat,
)

logger = logging.getLogger(__name__)

_PROC = Path("/proc")


def _read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


class _Snapshot:
    """Raw counter snapshot used to compute rates on the next sample."""

    __slots__ = ("mono", "cpu", "net", "disk")

    def __init__(
        self, mono: float, cpu: dict[str, int], net: dict[str, dict[str, int]], disk: dict[str, dict[str, int]]
    ):
        self.mono = mono
        self.cpu = cpu
        self.net = net
        self.disk = disk


class SystemSampler:
    """Samples /proc-based system metrics into memory and a JSONL file.

    Use as an async context manager::

        async with SystemSampler(metrics_dir / "system.jsonl", interval_s=1.0) as sampler:
            await record_runs(...)
        sampler.summary()  # aggregates over every sample taken

    On hosts without /proc (non-Linux) the sampler collects nothing and
    logs one warning, so the surrounding run is unaffected.
    """

    def __init__(
        self,
        out_path: Path | None,
        interval_s: float = 1.0,
        *,
        probe: ResourceProbe | None = None,
        resource_probe: bool = False,
    ) -> None:
        if interval_s <= 0:
            raise ValueError(f"interval_s must be positive, got {interval_s}")
        self.out_path = Path(out_path) if out_path is not None else None
        self.interval_s = interval_s
        self.samples: list[dict[str, Any]] = []
        # Opt-in AgentEnv resource probe (cgroup / slots / firecracker / API).
        self._probe: ResourceProbe | None = (
            probe if probe is not None else (ResourceProbe() if resource_probe else None)
        )
        self._probe_raw: list[dict[str, Any]] = []
        self._last_ts: float | None = None
        self._available = (_PROC / "stat").exists()
        self._task: asyncio.Task[None] | None = None
        self._stop = asyncio.Event()
        self._fh = None
        self._prev: _Snapshot | None = None
        self._devices: frozenset[str] | None = None
        try:
            self._devices = frozenset(p.name for p in (Path("/sys/block").iterdir()) if p.is_dir())
        except OSError:
            self._devices = frozenset()

    async def __aenter__(self) -> SystemSampler:
        await self.start()
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.stop()

    async def start(self) -> None:
        if not self._available:
            logger.warning("no /proc on this host: system metrics collection is disabled")
            return
        if self._task is not None:
            raise RuntimeError("sampler already started")
        if self.out_path is not None:
            self.out_path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = self.out_path.open("w", encoding="utf-8")
        self._task = asyncio.create_task(self._loop(), name="system-metrics-sampler")

    async def stop(self) -> None:
        self._stop.set()
        if self._task is not None:
            await self._task
            self._task = None
        if self._fh is not None:
            self._fh.flush()
            self._fh.close()
            self._fh = None
        if self._probe is not None and self.out_path is not None:
            self._write_probe_files()

    async def _loop(self) -> None:
        # First sample establishes the rate baseline; the loop then samples
        # every interval until stop() is set (wait_for wakes early on stop).
        self._record(await asyncio.to_thread(self._read_sample))
        while True:
            try:
                await asyncio.wait_for(self._stop.wait(), timeout=self.interval_s)
                break
            except asyncio.TimeoutError:  # distinct from TimeoutError on 3.10, unified on 3.11+
                self._record(await asyncio.to_thread(self._read_sample))

    # --- one sample ---

    def _read_sample(self) -> dict[str, Any]:
        mono = time.monotonic()
        cpu = parse_cpu_stat(_read(_PROC / "stat"))
        mem = parse_meminfo(_read(_PROC / "meminfo"))
        loadavg = parse_loadavg(_read(_PROC / "loadavg"))
        self_status = parse_self_status(_read(_PROC / "self" / "status"))
        net = parse_net_dev(_read(_PROC / "net" / "dev"))
        disk = parse_diskstats(_read(_PROC / "diskstats"), self._devices)

        sample: dict[str, Any] = {
            "ts": time.time(),
            "mono": mono,
            "mem": mem,
            "loadavg": loadavg,
            "self": self_status,
        }
        psi = {}
        for kind in ("cpu", "memory", "io"):
            parsed = parse_pressure(_read(_PROC / "pressure" / kind))
            if parsed:
                psi[kind] = parsed
        if psi:
            sample["psi"] = psi
        vmstat = parse_vmstat(_read(_PROC / "vmstat"))
        if vmstat:
            sample["vmstat"] = vmstat
        prev = self._prev
        if prev is not None:
            interval = mono - prev.mono
            sample["cpu"] = procfs.cpu_percent(prev.cpu, cpu)
            sample["net"] = self._net_rates(prev.net, net, interval)
            sample["disk"] = self._disk_rates(prev.disk, disk, interval)
        self._prev = _Snapshot(mono, cpu, net, disk)
        return sample

    @staticmethod
    def _net_rates(prev: dict[str, dict[str, int]], cur: dict[str, dict[str, int]], interval: float) -> dict[str, Any]:
        rx = tx = 0
        by_iface: dict[str, dict[str, float]] = {}
        for name, counters in cur.items():
            previous = prev.get(name)
            if previous is None:
                continue
            rx_bps = procfs.rate(previous["rx_bytes"], counters["rx_bytes"], interval)
            tx_bps = procfs.rate(previous["tx_bytes"], counters["tx_bytes"], interval)
            by_iface[name] = {"rx_bps": round(rx_bps, 1), "tx_bps": round(tx_bps, 1)}
            rx += rx_bps
            tx += tx_bps
        return {"rx_bps": round(rx, 1), "tx_bps": round(tx, 1), "by_iface": by_iface}

    @staticmethod
    def _disk_rates(prev: dict[str, dict[str, int]], cur: dict[str, dict[str, int]], interval: float) -> dict[str, Any]:
        read_bps = write_bps = 0.0
        by_device: dict[str, dict[str, float]] = {}
        for name, counters in cur.items():
            previous = prev.get(name)
            if previous is None:
                continue
            r = procfs.rate(previous["sectors_read"], counters["sectors_read"], interval)
            w = procfs.rate(previous["sectors_written"], counters["sectors_written"], interval)
            by_device[name] = {"read_bps": round(r, 1), "write_bps": round(w, 1)}
            read_bps += r
            write_bps += w
        return {"read_bps": round(read_bps, 1), "write_bps": round(write_bps, 1), "by_device": by_device}

    def _probe_files(self) -> dict[str, Path]:
        base = self.out_path.parent if self.out_path is not None else Path(".")
        return {
            "per_sandbox": base / "per_sandbox.jsonl",
            "cgroup_slots": base / "cgroup_slots.jsonl",
            "resources": base / "resources.jsonl",
        }

    def _write_probe_files(self) -> None:
        files = self._probe_files()
        files["per_sandbox"].parent.mkdir(parents=True, exist_ok=True)
        with files["per_sandbox"].open("w", encoding="utf-8") as fh:
            for row in self._probe_raw:
                ts = row.get("ts")
                for srow in row.get("sandbox_rows") or []:
                    fh.write(json.dumps({"ts": ts, **srow}, ensure_ascii=False, default=str) + "\n")
        with files["cgroup_slots"].open("w", encoding="utf-8") as fh:
            for row in self._probe_raw:
                if row.get("slot_count"):
                    fh.write(
                        json.dumps(
                            {"ts": row.get("ts"), "slots": row.get("slots") or []}, ensure_ascii=False, default=str
                        )
                        + "\n"
                    )
        with files["resources"].open("w", encoding="utf-8") as fh:
            for row in self._probe_raw:
                fh.write(
                    json.dumps({k: v for k, v in row.items() if k != "sandbox_rows"}, ensure_ascii=False, default=str)
                    + "\n"
                )

    def _probe_sample(self, ts: float, interval_s: float) -> dict[str, Any]:
        """Run the AgentEnv probe synchronously (called from a worker thread)."""
        if self._probe is None:
            return {}
        try:
            return self._probe.sample(ts, interval_s)
        except Exception as exc:  # never break trajectory collection
            logger.debug("resource probe failed: %r", exc)
            return {}

    def resource_summary(self) -> dict[str, Any] | None:
        """Aggregate the probe samples (cgroup / oversub / sandboxes)."""
        if self._probe is None:
            return None
        from .trajectory import summarize_resources

        return summarize_resources(self._probe_raw, sandbox_lifetimes=self._probe.sandbox_lifetimes())

    def _record(self, sample: dict[str, Any]) -> None:
        self.samples.append(sample)
        if self._fh is not None:
            self._fh.write(json.dumps(sample, separators=(",", ":")) + "\n")
        if self._probe is not None:
            ts = float(sample.get("ts") or time.time())
            interval = (ts - self._last_ts) if self._last_ts is not None else self.interval_s
            self._last_ts = ts
            probe_row = self._probe_sample(ts, max(interval, 1e-3))
            if probe_row:
                probe_row["ts"] = ts
                self._probe_raw.append(probe_row)
                sample["probe"] = {k: v for k, v in probe_row.items() if k != "sandbox_rows"}
