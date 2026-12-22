"""Tests for the oversubscription-oriented metrics added to the collector.

Covers: PSI/vmstat parsers, AgentEnv cgroup/slot/firecracker parsers, sandbox
oversubscription math, exchange-level trajectory timing (TTFT, inter-turn gap,
tokens, tool names), replay timeline gaps, DSH session.jsonl parsing,
resource aggregation and the cross-tag comparison report.
"""

from __future__ import annotations

import json

from uni_agent_replay.collector import (
    build_comparison,
    comparison_markdown,
    parse_session_jsonl,
    summarize_exchange_records,
    summarize_fc_procs,
    summarize_replay_timeline,
    summarize_resources,
    summarize_sandboxes,
)
from uni_agent_replay.collector.cgroup import (
    parse_cgroup_stat,
    parse_cpu_max,
    parse_kv_int,
    parse_limit,
    read_cgroup_dir,
    read_firecracker_procs,
    read_slot_cgroups,
)
from uni_agent_replay.collector.procfs import parse_pressure, parse_vmstat
from uni_agent_replay.collector.trajectory import (
    aggregate_runs,
    comparison_row,
    decode_response_tool_calls,
    decode_response_usage,
    summarize_dsh_sessions_dir,
)

PSI_FIXTURE = (
    "some avg10=1.50 avg60=0.80 avg300=0.25 total=123456\nfull avg10=0.30 avg60=0.10 avg300=0.05 total=65432\n"
)
VMSTAT_FIXTURE = "oom_kill 2\npgmajfault 44\npgfault 9999\nnr_free_pages 555\nother 1\n"
CPU_STAT_FIXTURE = (
    "usage_usec 2000000\nuser_usec 1500000\nsystem_usec 500000\n"
    "nr_periods 100\nnr_throttled 12\nthrottled_usec 340000\n"
)
MEM_STAT_FIXTURE = "anon 1000\nfile 2000\nshmem 300\nslab 50\nother 9\n"
MEM_EVENTS_FIXTURE = "low 0\nhigh 3\nmax 0\noom 0\noom_kill 1\noom_group_kill 0\n"


def test_parse_pressure_and_vmstat() -> None:
    psi = parse_pressure(PSI_FIXTURE)
    assert psi["some_avg60"] == 0.8 and psi["full_total"] == 65432
    vm = parse_vmstat(VMSTAT_FIXTURE)
    assert vm == {"oom_kill": 2, "pgmajfault": 44, "pgfault": 9999, "nr_free_pages": 555}


def test_parse_cgroup_stat_derives_cores_and_throttle() -> None:
    out = parse_cgroup_stat(
        cpu_stat=CPU_STAT_FIXTURE,
        cpu_max="1000000 100000\n",
        memory_current="5000",
        memory_peak="6000",
        memory_max="1073741824",
        memory_high="max",
        swap_current="128",
        memory_events=MEM_EVENTS_FIXTURE,
        memory_stat=MEM_STAT_FIXTURE,
        prev_cpu_stat={"usage_usec": 1000000, "nr_periods": 50, "nr_throttled": 2, "throttled_usec": 40000},
        interval_s=2.0,
    )
    assert out["cpu_max"] == {"quota_us": 1000000, "period_us": 100000, "cores": 10.0}
    assert out["cpu_cores"] == 0.5  # 1s of CPU over a 2s interval
    assert out["throttle_pct_delta"] == 20.0  # 10 of 50 periods throttled
    assert out["nr_throttled_delta"] == 10
    assert out["memory_current_bytes"] == 5000
    assert out["memory_max_bytes"] == 1073741824
    assert out["memory_high_bytes"] is None
    assert out["memory_events"]["oom_kill"] == 1
    assert out["memory_stat"]["anon"] == 1000


def test_parse_cpu_max_and_limit_variants() -> None:
    assert parse_cpu_max("max 100000") == {"quota_us": None, "period_us": 100000, "cores": None}
    assert parse_cpu_max("bad") == {"quota_us": None, "period_us": None, "cores": None}
    assert parse_limit("max") is None and parse_limit("4096") == 4096
    assert parse_kv_int("a 1\nb x\nc 3\n") == {"a": 1, "c": 3}


def test_read_cgroup_dir_and_slots_from_fake_tree(tmp_path) -> None:
    base = tmp_path / "aenv"
    base.mkdir()
    (base / "cpu.stat").write_text(CPU_STAT_FIXTURE, encoding="utf-8")
    (base / "cpu.max").write_text("500000 100000\n", encoding="utf-8")
    (base / "memory.current").write_text("1000", encoding="utf-8")
    (base / "memory.max").write_text("max", encoding="utf-8")
    (base / "memory.events").write_text(MEM_EVENTS_FIXTURE, encoding="utf-8")
    cg = read_cgroup_dir(str(base), None, 1.0)
    assert cg["cpu_max"]["cores"] == 5.0
    assert cg["memory_current_bytes"] == 1000
    assert read_cgroup_dir(str(tmp_path / "missing"), None, 1.0) == {}

    slot = base / "firecracker-slot-0"
    slot.mkdir()
    (slot / "cgroup.procs").write_text("101\n102\n", encoding="utf-8")
    (slot / "cpu.stat").write_text(CPU_STAT_FIXTURE, encoding="utf-8")
    (slot / "memory.current").write_text("2048", encoding="utf-8")
    (slot / "memory.peak").write_text("4096", encoding="utf-8")
    (slot / "memory.max").write_text("8192", encoding="utf-8")
    (slot / "memory.events").write_text(MEM_EVENTS_FIXTURE, encoding="utf-8")
    (slot / "memory.stat").write_text(MEM_STAT_FIXTURE, encoding="utf-8")
    slots = read_slot_cgroups(str(base))
    assert len(slots) == 1
    assert slots[0]["slot"] == "firecracker-slot-0"
    assert slots[0]["pid_count"] == 2
    assert slots[0]["memory_current_bytes"] == 2048
    assert slots[0]["memory_events"]["oom_kill"] == 1
    assert slots[0]["memory_stat"] == {"anon": 1000, "file": 2000, "shmem": 300}


def test_read_firecracker_procs_and_summary(tmp_path) -> None:
    proc = tmp_path / "proc"
    fc = proc / "321"
    fc.mkdir(parents=True)
    (fc / "comm").write_text("firecracker\n", encoding="utf-8")
    (fc / "status").write_text("Name:\tfirecracker\nVmRSS:\t  2048 kB\n", encoding="utf-8")
    (fc / "smaps_rollup").write_text("Rss: 0 kB\nPss:  1024 kB\n", encoding="utf-8")
    stat = "321 (firecracker) S 1 1 1 0 -1 0 0 0 0 0 100 50 0 0 20 0 1 0 10 100 50\n"
    (fc / "stat").write_text(stat, encoding="utf-8")
    (fc / "cgroup").write_text("0::/aenv/firecracker-slot-3\n", encoding="utf-8")
    procs = read_firecracker_procs(str(proc))
    assert len(procs) == 1
    p = procs[0]
    assert p["pid"] == 321 and p["slot"] == "firecracker-slot-3"
    assert p["rss_bytes"] == 2048 * 1024 and p["pss_bytes"] == 1024 * 1024
    fc_row, cur = summarize_fc_procs(procs, prev_jiffies={321: 100}, interval_s=2.0, clk_tck=100.0)
    assert fc_row["count"] == 1
    assert fc_row["pss_to_rss_ratio"] == 0.5
    assert fc_row["cpu_cores"] == 0.25  # 50 jiffies / 100 Hz / 2 s
    assert cur == {321: 150}


def test_summarize_sandboxes_oversub_ratios() -> None:
    sandboxes = [
        {"sandboxID": "s1", "alias": "tpl", "state": "running", "cpuCount": 2, "memoryMB": 4096},
        {"sandboxID": "s2", "alias": "tpl", "state": "running", "cpuCount": 4, "memoryMB": 8192},
        {"sandboxID": "s3", "alias": "tpl", "state": "paused", "cpuCount": 8, "memoryMB": 16384},
    ]
    guest = {"s1": {"cpuUsedPct": 12.5, "memUsed": 1024}, "s2": {"cpuUsedPct": 40.0, "memUsed": 2048}}
    summary, rows = summarize_sandboxes(sandboxes, guest, cpu_capacity_cores=4.0, mem_capacity_bytes=8 * 1024**3)
    assert summary["sandbox_count"] == 2
    assert summary["allocated_vcpu"] == 6
    assert summary["allocated_mem_mb"] == 12288
    assert summary["oversub"]["cpu_ratio"] == 1.5
    assert summary["oversub"]["mem_declared_ratio"] == 1.5  # 12 GiB declared / 8 GiB capacity
    assert [r["sandbox_id"] for r in rows] == ["s1", "s2"]
    assert rows[0]["guest"]["cpuUsedPct"] == 12.5


def test_summarize_exchange_records_timing_tokens_and_gaps() -> None:
    def sse_usage(prompt: int, completion: int, tool: str | None = None) -> bytes:
        lines = []
        if tool:
            lines.append(
                "data: "
                + json.dumps({"choices": [{"delta": {"tool_calls": [{"index": 0, "function": {"name": tool}}]}}]})
            )
        lines.append(
            "data: " + json.dumps({"choices": [{"delta": {}, "finish_reason": "tool_calls" if tool else "stop"}]})
        )
        lines.append(
            "data: "
            + json.dumps(
                {
                    "choices": [],
                    "usage": {
                        "prompt_tokens": prompt,
                        "completion_tokens": completion,
                        "prompt_tokens_details": {"cached_tokens": 5},
                        "completion_tokens_details": {"reasoning_tokens": 7},
                    },
                }
            )
        )
        lines.append("data: [DONE]")
        return ("\n\n".join(lines) + "\n\n").encode()

    records = [
        {
            "index": 0,
            "response_status": 200,
            "complete": True,
            "request_bytes": 10,
            "response_bytes": 100,
            "chunk_count": 3,
            "started_at": 100.0,
            "upstream_started_at": 100.1,
            "upstream_done_at": 102.1,
            "upstream_started_mono_ns": 1_000_000_000,
            "_chunks": [{"m": 1_100_000_000}, {"m": 1_500_000_000}, {"m": 2_100_000_000}],
        },
        {
            "index": 1,
            "response_status": 200,
            "complete": True,
            "request_bytes": 20,
            "response_bytes": 200,
            "chunk_count": 1,
            "started_at": 105.0,
            "upstream_started_at": 105.1,
            "upstream_done_at": 106.1,
            "upstream_started_mono_ns": 5_000_000_000,
            "_chunks": [{"m": 5_200_000_000}],
        },
    ]
    blobs = {0: sse_usage(100, 50, tool="bash"), 1: sse_usage(120, 10)}
    out = summarize_exchange_records(records, read_blob=lambda i: blobs[i])
    assert out["exchanges"] == 2
    assert out["ttft_ms"]["n"] == 2
    assert out["ttft_ms"]["p50"] in (100.0, 200.0)
    assert out["decode_ms"]["n"] == 1
    assert abs(out["decode_ms"]["p50"] - 1000.0) < 0.01
    assert out["inter_turn_gap_ms"]["n"] == 1
    assert abs(out["inter_turn_gap_ms"]["p50"] - 2900.0) < 0.01  # 105.0 - 102.1 s
    assert out["tokens"] == {"prompt": 220, "completion": 60, "cached": 10, "reasoning": 14, "reported": 2}
    assert out["tool_call_names"] == {"bash": 1}
    assert out["finish_reasons"] == {"tool_calls": 1, "stop": 1}
    assert out["tool_calls_total"] == 1
    assert out["error_responses"] == 0 and out["incomplete_exchanges"] == 0


def test_decode_usage_and_tool_calls_from_json_completion() -> None:
    body = json.dumps(
        {
            "choices": [
                {
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "hi", "tool_calls": [{"function": {"name": "submit"}}]},
                }
            ],
            "usage": {"prompt_tokens": 3, "completion_tokens": 4, "total_tokens": 7},
        }
    ).encode()
    assert decode_response_usage(body)["total_tokens"] == 7
    tc = decode_response_tool_calls(body)
    assert tc == {"tool_calls": ["submit"], "finish_reason": "stop", "assistant_message": 1}


def test_summarize_replay_timeline_gaps() -> None:
    timeline = [
        {
            "index": 0,
            "started_at": 10.0,
            "served_at": 10.5,
            "served_ms": 500.0,
            "pacing_pause_ms": 0.0,
            "recorded_model_ms": 400.0,
        },
        {
            "index": 1,
            "started_at": 13.0,
            "served_at": 13.2,
            "served_ms": 200.0,
            "pacing_pause_ms": 100.0,
            "recorded_model_ms": 150.0,
        },
    ]
    out = summarize_replay_timeline([timeline])
    assert out["replay_model_ms"]["n"] == 2
    assert out["replay_inter_turn_gap_ms"]["n"] == 1
    assert abs(out["replay_inter_turn_gap_ms"]["p50"] - 2500.0) < 0.01  # 13.0 - 10.5 s
    assert out["recorded_model_ms"]["max"] == 400.0


def test_parse_session_jsonl_and_dir(tmp_path) -> None:
    events = [
        {"type": "step/start", "time": 1000, "data": {"step": 1}},
        {"type": "tool/call", "time": 1100, "data": {"callId": "c1", "name": "bash"}},
        {
            "type": "tool/result",
            "time": 1600,
            "data": {"step": 1, "message": {"source": {"callId": "c1"}, "content": [{"isError": False}]}},
        },
        {"type": "step/end", "time": 2000, "data": {"step": 1}},
        {"type": "assistant/message", "time": 1700, "data": {}},
    ]
    parsed = parse_session_jsonl(events)
    assert parsed["steps"] == 1 and parsed["tool_calls"] == 1 and parsed["assistant_messages"] == 1
    assert parsed["tool_time_ms"]["p50"] == 500.0
    assert parsed["by_tool"]["bash"]["calls"] == 1
    assert parsed["steps_ms"]["p50"] == 1000.0
    run_dir = tmp_path / "run1" / "dsh_sessions"
    run_dir.mkdir(parents=True)
    (run_dir / "a.session.jsonl").write_text("\n".join(json.dumps(e) for e in events) + "\n", encoding="utf-8")
    out = summarize_dsh_sessions_dir(tmp_path)
    assert out["files"] == 1 and out["tool_calls"] == 1
    assert out["by_tool"]["bash"]["sessions"] == 1


def test_summarize_resources_and_comparison(tmp_path) -> None:
    rows = [
        {
            "ts": 1.0,
            "cgroup": {
                "cpu_cores": 2.0,
                "memory_current_bytes": 1000,
                "memory_peak_bytes": 2000,
                "swap_current_bytes": 10,
                "throttle_pct_delta": 5.0,
                "cpu_stat": {"nr_throttled": 3},
                "memory_events": {"oom_kill": 0},
                "cpu_max": {"cores": 10.0},
                "memory_max_bytes": 10_000,
            },
            "fc": {"count": 2, "rss_bytes": 4000, "pss_bytes": 2000, "cpu_cores": 0.5, "pss_to_rss_ratio": 0.5},
            "slot_count": 2,
            "slot_cpu_cores_sum": 0.4,
            "slots": [
                {
                    "slot": "firecracker-slot-0",
                    "cpu_nr_throttled": 1,
                    "cpu_throttled_usec": 100,
                    "memory_current_bytes": 800,
                    "memory_events": {"oom_kill": 0},
                }
            ],
            "sandbox_count": 2,
            "allocated_vcpu": 4,
            "allocated_mem_mb": 8192,
            "oversub": {"cpu_ratio": 0.4, "mem_declared_ratio": 0.8},
            "numa": {"nodes": {"node0": {"MemUsed": 123}}},
        },
        {
            "ts": 2.0,
            "cgroup": {
                "cpu_cores": 4.0,
                "memory_current_bytes": 3000,
                "memory_peak_bytes": 4000,
                "swap_current_bytes": 20,
                "throttle_pct_delta": 15.0,
                "cpu_stat": {"nr_throttled": 9},
                "memory_events": {"oom_kill": 1},
                "cpu_max": {"cores": 10.0},
                "memory_max_bytes": 10_000,
            },
            "fc": {"count": 3, "rss_bytes": 6000, "pss_bytes": 3000, "cpu_cores": 1.5, "pss_to_rss_ratio": 0.5},
            "slot_count": 1,
            "slot_cpu_cores_sum": 0.9,
            "slots": [
                {
                    "slot": "firecracker-slot-1",
                    "cpu_nr_throttled": 7,
                    "cpu_throttled_usec": 900,
                    "memory_current_bytes": 1200,
                    "memory_events": {"oom_kill": 1},
                }
            ],
            "sandbox_count": 3,
            "allocated_vcpu": 6,
            "allocated_mem_mb": 12288,
            "oversub": {"cpu_ratio": 0.6, "mem_declared_ratio": 1.2},
            "numa": {"nodes": {"node0": {"MemUsed": 456}}},
        },
    ]
    res = summarize_resources(rows, sandbox_lifetimes=[{"sandbox_id": "s1", "lifetime_s": 3.0}])
    assert res["samples"] == 2
    assert res["cgroup"]["cpu_cores"]["max"] == 4.0
    assert res["cgroup"]["oom_kills_total"] == 1
    assert res["firecracker"]["pss_to_rss_ratio"]["mean"] == 0.5
    assert res["slots"]["active_count"]["max"] == 2
    assert res["oversub"]["sandbox_count"]["max"] == 3
    assert res["numa"]["nodes"]["node0"]["MemUsed"] == 456
    assert res["sandboxes"][0]["sandbox_id"] == "s1"

    tag_dir = tmp_path / "run_a"
    tag_dir.mkdir()
    summary = {
        "mode": "replay",
        "system": {
            "sample_count": 2,
            "metrics": {
                "cpu.total": {"mean": 12.0, "p95": 30.0},
                "psi.memory.some_avg60": {"max": 4.5},
                "vmstat.oom_kill": {"delta_total": 1},
            },
        },
        "resources": res,
        "trajectory": {
            "runs": 2,
            "succeeded": 2,
            "failed": 0,
            "wall_s": {"p95": 12.5},
            "exchanges_total": 10,
            "replay_misses": 0,
            "reward_rate": 0.5,
            "finished_rate": 1.0,
            "inter_turn_gap_ms": {"p50": 100.0, "p95": 200.0, "p99": 300.0},
            "tool_time_ms": {"p50": 50.0, "p95": 80.0, "p99": 90.0},
        },
    }
    (tag_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    cmp = build_comparison({"a": tag_dir / "summary.json", "b": tmp_path / "missing.json"})
    assert cmp["runs"]["a"]["resources"]["cgroup_cpu_cores_mean"] == 3.0
    assert cmp["runs"]["a"]["trajectory"]["inter_turn_gap_p95_ms"] == 200.0
    assert cmp["runs"]["a"]["system"]["psi_memory_some_avg60_max"] == 4.5
    md = comparison_markdown(cmp)
    assert "| inter-turn gap p95 ms | 200.000 | - |" in md
    assert "cgroup oom kills" in md


def test_comparison_row_flattens_missing_fields() -> None:
    row = comparison_row({})
    assert row["system"]["cpu_total_mean"] is None
    assert row["resources"]["cgroup_oom_kills"] is None
    assert row["trajectory"]["reward_rate"] is None


def test_aggregate_runs_pools_distributions() -> None:
    runs = [
        {
            "exchanges": 1,
            "tokens": {"prompt": 10, "completion": 5},
            "per_exchange": [{"model_ms": 100.0, "ttft_ms": 30.0, "inter_turn_gap_ms": 20.0}],
        },
        {
            "exchanges": 1,
            "tokens": {"prompt": 20, "completion": 5},
            "per_exchange": [{"model_ms": 300.0, "ttft_ms": 50.0, "inter_turn_gap_ms": 40.0}],
        },
    ]
    agg = aggregate_runs("replay", runs)
    assert agg["runs"] == 2 and agg["exchanges"] == 2
    assert agg["model_latency_ms"]["mean"] == 200.0
    assert agg["ttft_ms"]["n"] == 2
    assert agg["inter_turn_gap_ms"]["p95"] == 40.0
    assert agg["tokens"]["prompt"] == 30


def test_replay_boundary_records_serving_timeline(tmp_path) -> None:
    """The replay boundary captures arrival / served times for latency metrics."""
    import asyncio

    import aiohttp

    from uni_agent_replay.fake_upstream import FakeUpstream, chat_response
    from uni_agent_replay.models import Manifest, RunMeta, now_iso
    from uni_agent_replay.server import RecordBoundary, ReplayBoundary
    from uni_agent_replay.store import Recording, RecordingWriter

    payload = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}

    async def record():
        writer = RecordingWriter(tmp_path, "rec-t", Manifest.new("rec-t", uni_agent_commit=None, plugin_version="t"))
        writer.begin_run(RunMeta(run_id="r1", created_at=now_iso(), task_config={}))
        fake = FakeUpstream(
            [{"kind": "json", "body": chat_response("a")}, {"kind": "json", "body": chat_response("b")}]
        )
        fake_base = await fake.start()
        boundary = RecordBoundary(writer, f"{fake_base}/v1")
        base = await boundary.start()
        try:
            async with aiohttp.ClientSession() as client:
                for _ in range(2):
                    async with client.post(f"{base}/rec/r1/v1/chat/completions", json=payload) as resp:
                        await resp.read()
        finally:
            await boundary.stop()
            await fake.stop()
        writer.finalize({})

    asyncio.run(record())
    recording = Recording.load(tmp_path, "rec-t")

    async def replay():
        boundary = ReplayBoundary(recording, run_map={"r1": "r1"})
        base = await boundary.start()
        try:
            async with aiohttp.ClientSession() as client:
                for _ in range(2):
                    async with client.post(f"{base}/rep/rec-t/r1/v1/chat/completions", json=payload) as resp:
                        await resp.read()
            return boundary.timing()
        finally:
            await boundary.stop()

    timing = asyncio.run(replay())
    rows = timing["r1"]
    assert len(rows) == 2
    assert rows[0]["started_at"] <= rows[1]["started_at"]
    assert all(r["served_ms"] >= 0 for r in rows)
    assert rows[0]["response_bytes"] > 0
    tl = summarize_replay_timeline([rows])
    assert tl["replay_model_ms"]["n"] == 2
    assert tl["replay_inter_turn_gap_ms"]["n"] == 1


def test_ttft_falls_back_to_wall_minus_decode_without_mono_anchor() -> None:
    """Exchange records carry no upstream_started_mono_ns; TTFT still derivable."""
    records = [
        {
            "index": 0,
            "response_status": 200,
            "complete": True,
            "request_bytes": 1,
            "response_bytes": 10,
            "chunk_count": 3,
            "started_at": 1.0,
            "upstream_started_at": 1.1,
            "upstream_done_at": 2.1,
            "_chunks": [{"m": 10_000_000_000}, {"m": 10_400_000_000}, {"m": 10_800_000_000}],
        }
    ]
    out = summarize_exchange_records(records)
    assert out["ttft_ms"]["n"] == 1
    assert abs(out["ttft_ms"]["p50"] - 200.0) < 0.01  # 1000ms wall - 800ms decode
    assert out["decode_ms"]["p50"] == 800.0


def test_retry_flags_mark_superseded_attempts() -> None:
    from uni_agent_replay.models import ExchangeRecord, mark_retry_flags

    def rec(index, started, done, complete=True, summary="S"):
        return ExchangeRecord(
            index=index,
            method="POST",
            path="/chat/completions",
            summary_kind="openai",
            summary=summary,
            request_bytes=1,
            request_sha256="",
            request_content_type=None,
            response_status=200,
            response_bytes=1,
            response_sha256="",
            response_content_type=None,
            response_content_encoding=None,
            started_at=started,
            request_done_at=started,
            upstream_started_at=started,
            upstream_done_at=done,
            complete=complete,
            chunk_count=1,
        )

    a = rec(0, 0.0, 10.0)
    b = rec(1, 5.0, 12.0)  # retry started before a finished -> a superseded
    c = rec(2, 20.0, 25.0)  # later, separate repeat (no overlap) -> c stays non-retry
    marked = mark_retry_flags([a, b, c])
    assert marked == [0]
    assert (a.attempt, a.retry) == (1, True)
    assert (b.attempt, b.retry) == (2, False)
    assert (c.attempt, c.retry) == (3, False)


def test_replay_state_skips_retries_and_counts_them() -> None:
    from uni_agent_replay.matcher import ReplayRunState
    from uni_agent_replay.models import ExchangeRecord

    def rec(index, started, done):
        return ExchangeRecord(
            index=index,
            method="POST",
            path="/chat/completions",
            summary_kind="openai",
            summary="S",
            request_bytes=1,
            request_sha256="",
            request_content_type=None,
            response_status=200,
            response_bytes=1,
            response_sha256="",
            response_content_type=None,
            response_content_encoding=None,
            started_at=started,
            request_done_at=started,
            upstream_started_at=started,
            upstream_done_at=done,
            complete=True,
            chunk_count=1,
        )

    records = [rec(0, 0.0, 10.0), rec(1, 5.0, 12.0)]
    state = ReplayRunState("r1", records)
    assert state.total == 1 and state.skipped_retries == 1
    from uni_agent_replay.protocols import RequestSummary

    got = state.match(RequestSummary(kind="openai", digest="S", model="m", stream=True))
    assert got.index == 1


def test_store_finalize_writes_attempt_retry(tmp_path) -> None:
    from uni_agent_replay.models import ExchangeRecord, Manifest, RunMeta, now_iso
    from uni_agent_replay.store import RecordingWriter

    writer = RecordingWriter(
        tmp_path, "rec-retry", Manifest.new("rec-retry", uni_agent_commit=None, plugin_version="t")
    )
    rw = writer.begin_run(RunMeta(run_id="r1", created_at=now_iso(), task_config={}))
    rw._records = [
        ExchangeRecord(
            index=0,
            method="POST",
            path="/v1/chat/completions",
            summary_kind="openai",
            summary="S",
            request_bytes=1,
            request_sha256="",
            request_content_type=None,
            response_status=200,
            response_bytes=1,
            response_sha256="",
            response_content_type=None,
            response_content_encoding=None,
            started_at=0.0,
            request_done_at=0.0,
            upstream_started_at=0.0,
            upstream_done_at=10.0,
            complete=True,
        ),
        ExchangeRecord(
            index=1,
            method="POST",
            path="/v1/chat/completions",
            summary_kind="openai",
            summary="S",
            request_bytes=1,
            request_sha256="",
            request_content_type=None,
            response_status=200,
            response_bytes=1,
            response_sha256="",
            response_content_type=None,
            response_content_encoding=None,
            started_at=5.0,
            request_done_at=5.0,
            upstream_started_at=5.0,
            upstream_done_at=12.0,
            complete=True,
        ),
    ]
    for r in rw._records:
        (tmp_path / "rec-retry" / "runs" / "r1" / "blobs" / f"req-{r.index:06d}.bin").write_bytes(b"x")
    writer.finalize({})
    lines = (tmp_path / "rec-retry" / "runs" / "r1" / "exchanges.jsonl").read_text(encoding="utf-8").splitlines()
    import json

    rows = [json.loads(line) for line in lines if line.strip()]
    assert rows[0]["retry"] is True and rows[0]["attempt"] == 1
    assert rows[1]["retry"] is False and rows[1]["attempt"] == 2


def test_merge_metrics_replaces_system_and_resources(tmp_path) -> None:
    import asyncio
    import json

    from uni_agent_replay.cli import _cmd_merge_metrics

    xc_dir = tmp_path / "xc_metrics"
    xc_dir.mkdir()
    summary = {
        "mode": "record",
        "system": {"sample_count": 2, "metrics": {}},
        "resources": {"samples": 2},
        "trajectory": {"runs": 1},
    }
    (xc_dir / "summary.json").write_text(json.dumps(summary), encoding="utf-8")
    host_dir = tmp_path / "host_metrics"
    host_dir.mkdir()
    host = {
        "tag": "smoke",
        "host": "server1",
        "system": {"sample_count": 5, "metrics": {"cpu.total": {"mean": 1.2}}},
        "resources": {"samples": 5, "oversub": {"sandbox_count": {"max": 11}}},
    }
    (host_dir / "collector_summary.json").write_text(json.dumps(host), encoding="utf-8")
    (host_dir / "resources.jsonl").write_text("{}\n", encoding="utf-8")
    args = type(
        "A",
        (),
        {
            "summary": xc_dir / "summary.json",
            "host_summary": host_dir / "collector_summary.json",
            "out": None,
            "no_out_dir": False,
        },
    )()
    rc = asyncio.run(_cmd_merge_metrics(args))
    assert rc == 0
    merged = json.loads((xc_dir / "summary.json").read_text(encoding="utf-8"))
    assert merged["system"]["sample_count"] == 5
    assert merged["resources"]["oversub"]["sandbox_count"]["max"] == 11
    assert merged["collector_host"]["host"] == "server1"
    assert (xc_dir / "resources.jsonl").is_file()
    assert merged["trajectory"] == {"runs": 1}


# ---------------------------------------------------------------------------
# Gateway <-> LLMServer boundary adaptation
# ---------------------------------------------------------------------------
class _FakeTokenizer:
    """Byte tokenizer: 1 char == 1 token id (good enough for digest tests)."""

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i) for i in ids)

    def encode(self, text, add_special_tokens=False):
        return [ord(c) for c in text]


class _FakeInner:
    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    async def generate(self, request_id, *, prompt_ids, sampling_params, **kw):
        from uni_agent_replay.gateway import TokenOutputView

        self.calls.append((request_id, list(prompt_ids), dict(sampling_params)))
        o = self.outputs.pop(0)
        return TokenOutputView(token_ids=o, stop_reason="completed")


async def _make_gateway_recording(tmp_path):
    from uni_agent_replay.gateway import RecordingLLMClient
    from uni_agent_replay.models import Manifest, RunMeta, now_iso
    from uni_agent_replay.store import RecordingWriter

    tok = _FakeTokenizer()
    writer = RecordingWriter(tmp_path, "gw-rec", Manifest.new("gw-rec", uni_agent_commit=None, plugin_version="t"))
    writer.begin_run(RunMeta(run_id="r1", created_at=now_iso(), task_config={"name": "t"}))
    inner = _FakeInner([[65, 66, 67], [68]])
    rec = RecordingLLMClient(inner, writer, tokenizer=tok)
    out1 = await rec.generate("r1", prompt_ids=[1, 2, 3], sampling_params={"temperature": 0.0, "max_tokens": 8})
    out2 = await rec.generate(
        "r1", prompt_ids=[1, 2, 3, 65, 66, 67, 9], sampling_params={"temperature": 0.0, "max_tokens": 8}
    )
    assert out1.token_ids == [65, 66, 67] and out2.token_ids == [68]
    writer.finalize({})
    from uni_agent_replay.store import Recording

    return Recording.load(tmp_path, "gw-rec", verify=True), writer


def test_gateway_request_summary_ignores_tool_result_text() -> None:
    from uni_agent_replay.gateway import gateway_request_summary

    tok = _FakeTokenizer()
    a = gateway_request_summary(tok.encode("x<tool_result>one</tool_result>y"), {"temperature": 0}, tok)
    b = gateway_request_summary(tok.encode("x<tool_result>two</tool_result>y"), {"temperature": 0}, tok)
    c = gateway_request_summary(tok.encode("x<tool_result>one</tool_result>z"), {"temperature": 0}, tok)
    assert a.kind == "gw-token-v1"
    assert a.digest == b.digest
    assert a.digest != c.digest


def test_gateway_recording_client_writes_exchanges(tmp_path) -> None:
    import asyncio

    rec, _ = asyncio.run(_make_gateway_recording(tmp_path))
    assert rec.run_ids() == ["r1"]
    ex = rec.exchanges("r1")
    assert [e.record.response_bytes > 0 for e in ex] == [True, True]
    assert all(e.record.complete for e in ex)
    assert all(e.record.path == "/gateway/generate" for e in ex)


def test_gateway_replay_client_serves_and_counts(tmp_path) -> None:
    import asyncio

    from uni_agent_replay.gateway import ReplayLLMClient

    rec, _ = asyncio.run(_make_gateway_recording(tmp_path))
    backend = ReplayLLMClient(rec, run_map={"r1": "r1"}, tokenizer=_FakeTokenizer())
    out = asyncio.run(
        backend.generate("r1", prompt_ids=[1, 2, 3], sampling_params={"temperature": 0.0, "max_tokens": 8})
    )
    assert out.token_ids == [65, 66, 67]
    out2 = asyncio.run(
        backend.generate(
            "r1", prompt_ids=[1, 2, 3, 65, 66, 67, 9], sampling_params={"temperature": 0.0, "max_tokens": 8}
        )
    )
    assert out2.token_ids == [68]
    stats = backend.stats()["r1"]
    assert stats["total"] == 2 and stats["matched"] == 2 and stats["remaining"] == 0 and stats["misses"] == 0
    # Extra request -> miss
    try:
        asyncio.run(backend.generate("r1", prompt_ids=[9], sampling_params={"temperature": 0.0, "max_tokens": 8}))
        raise AssertionError("expected replay miss")
    except RuntimeError as exc:
        assert "replay miss" in str(exc)
    assert backend.stats()["r1"]["misses"] == 1
    assert len(backend.timing()["r1"]) == 2


def test_gateway_replay_client_replays_retry_skip(tmp_path) -> None:
    import asyncio

    from uni_agent_replay.gateway import ReplayLLMClient
    from uni_agent_replay.models import ExchangeRecord, Manifest, RunMeta, now_iso
    from uni_agent_replay.store import RecordingWriter

    tok = _FakeTokenizer()
    writer = RecordingWriter(tmp_path, "gw-retry", Manifest.new("gw-retry", uni_agent_commit=None, plugin_version="t"))
    rw = writer.begin_run(RunMeta(run_id="r1", created_at=now_iso(), task_config={}))
    body = b'{"request_id":"r1"}'
    from uni_agent_replay.canonical import sha256_bytes
    from uni_agent_replay.gateway import gateway_request_summary

    s = gateway_request_summary([1, 2], {"temperature": 0.0}, tok)

    def mk(idx, start, done, token):
        blob = ('{"token_ids":[' + str(token) + '],"stop_reason":"completed"}').encode()
        return ExchangeRecord(
            index=idx,
            method="POST",
            path="/gateway/generate",
            summary_kind=s.kind,
            summary=s.digest,
            request_bytes=len(body),
            request_sha256=sha256_bytes(body),
            request_content_type="application/json",
            response_status=200,
            response_bytes=len(blob),
            response_sha256=sha256_bytes(blob),
            response_content_type="application/json",
            response_content_encoding=None,
            started_at=start,
            request_done_at=start,
            upstream_started_at=start,
            upstream_done_at=done,
            complete=True,
        ), blob

    r0, b0 = mk(0, 1.0, 10.0, 1)
    r1, b1 = mk(1, 5.0, 12.0, 2)  # retry starts before r0 finished -> r0 is superseded
    for r, b in ((r0, b0), (r1, b1)):
        p = rw.blobs_dir / f"resp-{r.index:06d}.bin"
        p.write_bytes(b)
        (rw.blobs_dir / f"req-{r.index:06d}.bin").write_bytes(body)
        rw._records.append(r)
    rw._next_index = 2
    writer.finalize({})
    from uni_agent_replay.store import Recording

    rec = Recording.load(tmp_path, "gw-retry", verify=True)
    backend = ReplayLLMClient(rec, run_map={"r1": "r1"}, tokenizer=tok)
    out = asyncio.run(backend.generate("r1", prompt_ids=[1, 2], sampling_params={"temperature": 0.0}))
    assert out.token_ids == [2]  # the consumed (non-retry) attempt
    st = backend.stats()["r1"]
    assert st["skipped_retries"] == 1 and st["total"] == 1 and st["matched"] == 1


def test_http_completions_url_normalization() -> None:
    from uni_agent_replay.gateway import completions_url

    assert completions_url("http://h:8080/v1") == "http://h:8080/v1/completions"
    assert completions_url("http://h:8080/v1/") == "http://h:8080/v1/completions"
    assert completions_url("http://h:8080/v1/chat/completions") == "http://h:8080/v1/completions"
    assert completions_url("http://h:8080") == "http://h:8080/v1/completions"


def test_gw_tasks_eval_parsing_helpers() -> None:
    """Parsing/pytest-log helpers of gw_tasks (pure functions, no uni-agent import needed)."""
    import sys
    import types

    # stub uni_agent so gw_tasks can be imported without the framework
    if "uni_agent" not in sys.modules:
        uni = types.ModuleType("uni_agent")
        tasks = types.ModuleType("uni_agent.tasks")
        reg = types.ModuleType("uni_agent.tasks.registry")

        class _Task:
            pass

        class _TaskConfig:
            def __init__(self, **kw):
                self.__dict__.update(kw)

        class _TaskResult:
            def __init__(self, **kw):
                self.__dict__.update(kw)

        tasks.Task = _Task
        tasks.TaskConfig = _TaskConfig
        tasks.TaskResult = _TaskResult
        reg.register_task = lambda name: lambda cls: cls
        uni.tasks = tasks
        sys.modules["uni_agent"] = uni
        sys.modules["uni_agent.tasks"] = tasks
        sys.modules["uni_agent.tasks.registry"] = reg
    from uni_agent_replay import gw_tasks

    log = (
        "tests/test_a.py::test_one PASSED\n"
        "tests/test_a.py::test_two FAILED\n"
        "tests/test_a.py::test_three PASSED [ 50%]\n"
        "tests/test_a.py::test_four SKIPPED\n"
    )
    status = gw_tasks._parse_pytest_log(log)
    assert status["tests/test_a.py::test_one"] == "PASSED"
    assert status["tests/test_a.py::test_two"] == "FAILED"
    meta = {
        "FAIL_TO_PASS": ["tests/test_a.py::test_one"],
        "PASS_TO_PASS": ["tests/test_a.py::test_three", "tests/test_a.py::test_four"],
    }
    rep = gw_tasks._evaluate_reward(meta, log)
    assert rep["resolved"] is True and rep["fail_to_pass_ok"] and rep["pass_to_pass_ok"]
    meta2 = {"FAIL_TO_PASS": ["tests/test_a.py::test_two"], "PASS_TO_PASS": []}
    assert gw_tasks._evaluate_reward(meta2, log)["resolved"] is False
    script = gw_tasks._eval_script(
        {"test_patch": "diff --git a/x\n+++ b/tests/test_a.py\n", "base_commit": "abc", "test_cmd": "pytest -q"},
        "/workspace/repo",
    )
    assert "git apply" in script and "SWE_REWARD_START_7f3a" in script and "pytest -q tests/test_a.py" in script


def test_replay_client_pacing_max_s(tmp_path) -> None:
    import asyncio
    import time

    from uni_agent_replay.gateway import ReplayLLMClient
    from uni_agent_replay.models import Manifest, RunMeta, now_iso
    from uni_agent_replay.store import Recording, RecordingWriter

    tok = _FakeTokenizer()
    writer = RecordingWriter(tmp_path, "gw-pace", Manifest.new("gw-pace", uni_agent_commit=None, plugin_version="t"))
    from uni_agent_replay.gateway import RecordingLLMClient, TokenOutputView

    class _SlowInner:
        async def generate(self, request_id, *, prompt_ids, sampling_params, **kw):
            return TokenOutputView(token_ids=[1, 2], stop_reason="completed")

    writer.begin_run(RunMeta(run_id="r1", created_at=now_iso(), task_config={}))
    rec_client = RecordingLLMClient(_SlowInner(), writer, tokenizer=tok)
    asyncio.run(rec_client.generate("r1", prompt_ids=[1, 2], sampling_params={"temperature": 0.0}))
    writer.finalize({})
    rec = Recording.load(tmp_path, "gw-pace", verify=True)
    # make the recorded exchange look like it took 1.0 s
    ex_rec = rec.exchanges("r1")[0].record
    assert ex_rec.complete
    # monkeypatch a synthetic long latency via a tiny wrapper recording

    backend = ReplayLLMClient(rec, run_map={"r1": "r1"}, tokenizer=tok, pacing=True, pacing_max_s=0.05)
    # patch the record latency to 5 s
    rec.exchanges("r1")[0].record.__dict__["upstream_started_at"] = 0.0
    rec.exchanges("r1")[0].record.__dict__["started_at"] = 0.0
    rec.exchanges("r1")[0].record.__dict__["upstream_done_at"] = 5.0
    t0 = time.monotonic()
    asyncio.run(backend.generate("r1", prompt_ids=[1, 2], sampling_params={"temperature": 0.0}))
    dt = time.monotonic() - t0
    assert 0.03 <= dt < 0.5, dt  # capped at 0.05 s
    assert backend.timing()["r1"][0]["pacing_pause_ms"] >= 30


def test_load_allow_incomplete_drops_unfinished_attempts(tmp_path) -> None:

    from uni_agent_replay.canonical import sha256_bytes
    from uni_agent_replay.models import ExchangeRecord, Manifest, RunMeta, now_iso
    from uni_agent_replay.store import Recording, RecordingWriter

    writer = RecordingWriter(tmp_path, "gw-inc", Manifest.new("gw-inc", uni_agent_commit=None, plugin_version="t"))
    rw = writer.begin_run(RunMeta(run_id="r1", created_at=now_iso(), task_config={}))
    body = b'{"request_id":"r1"}'
    ok_blob = b'{"token_ids":[7],"stop_reason":"completed"}'
    # idx 0: failed attempt (retry=True, complete=False, no response blob)
    # idx 1: successful retry (complete=True)
    r0 = ExchangeRecord(
        index=0,
        method="POST",
        path="/gateway/generate",
        summary_kind="gw-token-v1",
        summary="S",
        request_bytes=len(body),
        request_sha256=sha256_bytes(body),
        request_content_type="application/json",
        response_status=200,
        response_bytes=0,
        response_sha256="",
        response_content_type="application/json",
        response_content_encoding=None,
        started_at=0.0,
        request_done_at=0.0,
        upstream_started_at=0.0,
        upstream_done_at=None,
        complete=False,
        error="upstream TimeoutError",
        attempt=1,
        retry=True,
    )
    r1 = ExchangeRecord(
        index=1,
        method="POST",
        path="/gateway/generate",
        summary_kind="gw-token-v1",
        summary="S",
        request_bytes=len(body),
        request_sha256=sha256_bytes(body),
        request_content_type="application/json",
        response_status=200,
        response_bytes=len(ok_blob),
        response_sha256=sha256_bytes(ok_blob),
        response_content_type="application/json",
        response_content_encoding=None,
        started_at=1.0,
        request_done_at=1.0,
        upstream_started_at=1.0,
        upstream_done_at=2.0,
        complete=True,
        attempt=2,
        retry=False,
    )
    rw._records = [r0, r1]
    rw._next_index = 2
    rw.blobs_dir.mkdir(parents=True, exist_ok=True)
    (rw.blobs_dir / "req-000000.bin").write_bytes(body)
    (rw.blobs_dir / "resp-000001.bin").write_bytes(ok_blob)
    (rw.blobs_dir / "req-000001.bin").write_bytes(body)
    writer.finalize({})
    import json as _json

    manifest = _json.load(open(tmp_path / "gw-inc" / "manifest.json", encoding="utf-8"))
    assert manifest["complete"] is False
    # default load rejects the incomplete recording
    try:
        Recording.load(tmp_path, "gw-inc")
        raise AssertionError("expected ValueError for incomplete recording")
    except ValueError:
        pass
    rec = Recording.load(tmp_path, "gw-inc", verify=False, allow_incomplete=True)
    ex = rec.exchanges("r1")
    assert len(ex) == 1 and ex[0].record.index == 1
    assert rec.read_response("r1", 1) == ok_blob
    # renumbered lookup: index-1 still resolves
    assert rec.read_request("r1", 1) == body
