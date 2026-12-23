"""Tail the AgentEnv server.log and extract per-sandbox lifecycle timestamps.

The two-node report scripts (``xiaoyiran/build_report.py``) measure sandbox
creation as ``creating sandbox`` -> ``sandbox launch completed`` from
server.log.  The collector therefore records those timestamps (plus delete
start/complete for the destroy tail) for every sandbox created while it runs,
into ``<metrics_dir>/server_lifecycle.jsonl`` (one JSON row per event, merged
by ``sandbox_id`` in the report).
"""

from __future__ import annotations

import json
import re
import threading
from pathlib import Path
from typing import Any

_TS = re.compile(r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d+)Z")
_SID = re.compile(r"sandbox_id=([0-9a-f-]+)")
_ANSI = re.compile(r"\[[0-9;]*m")
_DEFAULT_LOG = "/home/aenv/logs/server.log"


def _strip_ansi(line: str) -> str:
    return _ANSI.sub("", line)


def _ts_epoch(text: str) -> float | None:
    from datetime import datetime, timezone

    try:
        return datetime.strptime(text[:26], "%Y-%m-%dT%H:%M:%S.%f").replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
        return None


def classify_server_log_line(line: str) -> dict[str, Any] | None:
    """Return a lifecycle event row for a server.log line, or None."""
    line = _strip_ansi(line)
    if "sandbox_id=" not in line:
        return None
    m = _TS.match(line)
    sid = _SID.search(line)
    if not m or not sid:
        return None
    ts = _ts_epoch(m.group(1))
    if ts is None:
        return None
    row: dict[str, Any] = {"sandbox_id": sid.group(1)}
    if "creating sandbox" in line:
        row["creating"] = ts
    elif "sandbox launch completed" in line:
        row["launched"] = ts
    elif "deleting sandbox" in line:
        row["delete_started"] = ts
    elif "sandbox deleted" in line:
        row["deleted"] = ts
    else:
        return None
    return row


class ServerLogLifecycleTailer:
    """Background thread tailing server.log and appending lifecycle rows."""

    def __init__(self, out_path: Path, log_path: str = _DEFAULT_LOG, poll_s: float = 0.5) -> None:
        self.out_path = Path(out_path)
        self.log_path = Path(log_path)
        self.poll_s = poll_s
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._offset = 0
        self.rows: list[dict[str, Any]] = []

    def _drain(self, out_fh: Any) -> None:
        try:
            size = self.log_path.stat().st_size
        except OSError:
            return
        if size < self._offset:
            self._offset = 0
        if size == self._offset:
            return
        with self.log_path.open("rb") as fh:
            fh.seek(self._offset)
            chunk = fh.read(size - self._offset)
            self._offset = size
        for raw in chunk.split(b"\n"):
            line = raw.decode("utf-8", errors="replace")
            row = classify_server_log_line(line)
            if row is not None:
                self.rows.append(row)
                out_fh.write(json.dumps(row) + "\n")
                out_fh.flush()

    def _run(self) -> None:
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        with self.out_path.open("a", encoding="utf-8") as out_fh:
            while not self._stop.is_set():
                self._drain(out_fh)
                self._stop.wait(self.poll_s)
            self._drain(out_fh)

    def start(self, from_end: bool = True) -> None:
        """Start tailing; by default only lines written after start are captured."""
        try:
            self._offset = self.log_path.stat().st_size if from_end else 0
        except OSError:
            self._offset = 0
        self._thread = threading.Thread(target=self._run, name="aenv-server-log-tailer", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)
            self._thread = None
