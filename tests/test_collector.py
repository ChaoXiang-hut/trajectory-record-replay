"""System metrics collector: parsers, aggregation, sampler smoke."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from uni_agent_replay.collector import SystemSampler, metric_stats, summarize_samples, summarize_trajectory
from uni_agent_replay.collector.aggregate import percentile
from uni_agent_replay.collector.procfs import (
    cpu_percent,
    parse_cpu_stat,
    parse_diskstats,
    parse_loadavg,
    parse_meminfo,
    parse_net_dev,
    parse_self_status,
)
from uni_agent_replay.models import RunOutcome

STAT_FIXTURE = "cpu  100 0 50 800 10 0 0 0 0 0\ncpu0 50 0 25 400 5 0 0 0 0 0\n"
MEM_FIXTURE = (
    "MemTotal:       16000000 kB\n"
    "MemFree:         4000000 kB\n"
    "MemAvailable:    8000000 kB\n"
    "Buffers:          200000 kB\n"
    "Cached:          3500000 kB\n"
    "SwapTotal:       2000000 kB\n"
    "SwapFree:        2000000 kB\n"
    "Dirty:               100 kB\n"
)
LOAD_FIXTURE = "0.52 0.58 0.59 3/1200 12345\n"
NET_FIXTURE = (
    "Inter-|   Receive                                                |  Transmit\n"
    " face |bytes    packets errs drop fifo frame compressed multicast|bytes    packets errs drop fifo colls carrier compressed\n"
    "  eth0: 1000000    2000    0    0    0     0          0         0  500000    1800    0    0    0     0       0          0\n"
    "    lo: 999999999999    0    0    0    0     0          0         0 999999999999    0    0    0    0     0       0          0\n"
)
DISK_FIXTURE = (
    "   8       0 sda 12345 100 987654 3210 6789 200 654321 4321 0 0 0 0 0 0\n"
    "   8       1 sda1 100 10 9876 321 600 20 6543 432 0 0 0 0 0 0\n"
)
STATUS_FIXTURE = "Name:\tpython\nVmRSS:\t  102400 kB\nVmHWM:\t  204800 kB\nThreads:\t12\n"


def test_parse_cpu_stat_and_percent() -> None:
    first = parse_cpu_stat(STAT_FIXTURE)
    assert first["user"] == 100 and first["idle"] == 800
    second = parse_cpu_stat("cpu  150 0 60 840 20 0 0 0 0 0\n")
    pct = cpu_percent(first, second)
    # deltas: user 50, system 10, idle 40, iowait 10 -> 110 total ticks
    assert pct["user"] == round(50 / 110 * 100, 2)
    assert pct["total"] == round(100 - 40 / 110 * 100 - 10 / 110 * 100, 2)
    assert cpu_percent(first, first)["total"] == 0.0  # no ticks elapsed


def test_parse_meminfo_and_self_status() -> None:
    mem = parse_meminfo(MEM_FIXTURE)
    assert mem["MemTotal_mib"] == 15625.0
    assert mem["Cached_mib"] == 3417.97
    assert "MemFree_mib" in mem and "Dirty_mib" in mem
    status = parse_self_status(STATUS_FIXTURE)
    assert status == {"vmrss_mib": 100.0, "vmhwm_mib": 200.0, "threads": 12}


def test_parse_loadavg_and_net_dev() -> None:
    load = parse_loadavg(LOAD_FIXTURE)
    assert load == {"load1": 0.52, "load5": 0.58, "load15": 0.59, "procs_running": 3, "procs_total": 1200}
    net = parse_net_dev(NET_FIXTURE)
    assert "lo" not in net
    assert net["eth0"] == {"rx_bytes": 1000000, "tx_bytes": 500000}


def test_parse_diskstats_filters_partitions() -> None:
    stats = parse_diskstats(DISK_FIXTURE, frozenset({"sda"}))
    assert set(stats) == {"sda"}  # the sda1 partition is filtered out
    assert stats["sda"]["reads_completed"] == 12345
    assert stats["sda"]["sectors_read"] == 987654 * 512


def test_metric_stats_and_percentile() -> None:
    stats = metric_stats([1.0, 2.0, 3.0, 4.0, 5.0])
    assert stats["count"] == 5 and stats["mean"] == 3.0 and stats["max"] == 5.0
    assert percentile([1.0, 2.0, 3.0], 0.5) == 2.0
    assert percentile([], 0.95) == 0.0


def test_summarize_samples_and_trajectory() -> None:
    samples = [
        {"ts": 100.0, "cpu": {"total": 10.0}, "mem": {"MemAvailable_mib": 8000.0}, "loadavg": {"load1": 1.0}},
        {"ts": 101.0, "cpu": {"total": 30.0}, "mem": {"MemAvailable_mib": 7000.0}, "loadavg": {"load1": 3.0}},
    ]
    system = summarize_samples(samples)
    assert system["sample_count"] == 2
    assert system["metrics"]["cpu.total"]["mean"] == 20.0
    assert system["duration_s"] == 1.0
    outcomes = [
        RunOutcome(run_id="r1", wall_s=2.0, exchange_count=3, error=None),
        RunOutcome(run_id="r2", wall_s=4.0, exchange_count=5, error="boom"),
    ]
    trajectory = summarize_trajectory("record", outcomes, run_summaries=[{"request_bytes": 100, "response_bytes": 50}])
    assert trajectory["runs"] == 2 and trajectory["succeeded"] == 1
    assert trajectory["exchanges_recorded"] == 8
    assert trajectory["request_bytes_total"] == 100
    replay = summarize_trajectory("replay", outcomes)
    assert replay["exchanges_total"] == 0  # boundary stats empty in this fixture


@pytest.mark.skipif(not Path("/proc/stat").exists(), reason="needs /proc (Linux)")
def test_system_sampler_smoke(tmp_path):
    async def scenario():
        async with SystemSampler(tmp_path / "system.jsonl", interval_s=0.05) as sampler:
            await asyncio.sleep(0.18)
        return sampler

    sampler = asyncio.run(scenario())
    assert len(sampler.samples) >= 3  # baseline + interval samples
    lines = (tmp_path / "system.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(sampler.samples)
    parsed = [json.loads(line) for line in lines]
    assert all("mem" in sample and "loadavg" in sample for sample in parsed)
    assert any("cpu" in sample for sample in parsed[1:])
    summary = summarize_samples(sampler.samples)
    assert "cpu.total" in summary["metrics"]
    assert "mem.MemAvailable_mib" in summary["metrics"]
