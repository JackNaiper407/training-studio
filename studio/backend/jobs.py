"""The job queue: one SQLite file (CLAUDE.md §3: "a simple SQLite-backed queue for v1").

A job is one thing a compute adapter does for one run: train it, resume it, or export it. The run's own folder
(run.json, progress.json, metrics.jsonl, ...) stays the record of the run itself; the queue only knows what is
waiting, what is running where, and how each job ended.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ACTIVE = ("queued", "running")
STATUSES = ("queued", "running", "finished", "failed", "stopped", "cancelled")

SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,              -- train | resume | export
    run_id TEXT NOT NULL,
    run_dir TEXT NOT NULL,
    compute TEXT NOT NULL,
    status TEXT NOT NULL,            -- queued | running | finished | failed | stopped | cancelled
    args TEXT NOT NULL DEFAULT '{}', -- JSON: what the job needs (config, format, ...)
    created REAL NOT NULL,
    started REAL,
    ended REAL,
    pid INTEGER,
    exit_code INTEGER,
    stop_requested INTEGER NOT NULL DEFAULT 0,
    error TEXT,
    log_path TEXT
);
CREATE INDEX IF NOT EXISTS jobs_run ON jobs(run_id);
CREATE INDEX IF NOT EXISTS jobs_status ON jobs(status);
"""


@dataclass
class JobRow:
    id: int
    kind: str
    run_id: str
    run_dir: Path
    compute: str
    status: str
    args: dict[str, Any]
    created: float
    started: float | None
    ended: float | None
    pid: int | None
    exit_code: int | None
    stop_requested: bool
    error: str | None
    log_path: Path | None

    @property
    def active(self) -> bool:
        return self.status in ACTIVE

    def to_json(self) -> dict[str, Any]:
        return {
            "id": self.id, "kind": self.kind, "run_id": self.run_id, "compute": self.compute,
            "status": "stopping" if self.status == "running" and self.stop_requested else self.status,
            "created": _iso(self.created), "started": _iso(self.started), "ended": _iso(self.ended),
            "exit_code": self.exit_code, "error": self.error,
            "args": {k: v for k, v in self.args.items() if k != "config_yaml"},
        }


def _iso(t: float | None) -> str | None:
    return None if t is None else time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t))


class JobStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.path, check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._db.close()

    # ------------------------------------------------------------------ writes
    def add(self, kind: str, run_id: str, run_dir: Path, compute: str, args: dict[str, Any] | None = None,
            log_path: Path | None = None) -> JobRow:
        with self._lock:
            cur = self._db.execute(
                "INSERT INTO jobs (kind, run_id, run_dir, compute, status, args, created, log_path) "
                "VALUES (?, ?, ?, ?, 'queued', ?, ?, ?)",
                (kind, run_id, str(run_dir), compute, json.dumps(args or {}), time.time(),
                 str(log_path) if log_path else None))
            job_id = cur.lastrowid
        return self.get(job_id)

    def update(self, job_id: int, **fields: Any) -> JobRow:
        if not fields:
            return self.get(job_id)
        if "args" in fields:
            fields["args"] = json.dumps(fields["args"])
        cols = ", ".join(f"{k} = ?" for k in fields)
        with self._lock:
            self._db.execute(f"UPDATE jobs SET {cols} WHERE id = ?", (*fields.values(), job_id))
        return self.get(job_id)

    # ------------------------------------------------------------------ reads
    def get(self, job_id: int) -> JobRow | None:
        rows = self._query("SELECT * FROM jobs WHERE id = ?", (job_id,))
        return rows[0] if rows else None

    def list(self, status: tuple[str, ...] | None = None, run_id: str | None = None, kind: tuple[str, ...] | None = None,
             limit: int | None = None) -> list[JobRow]:
        where, params = [], []
        if status:
            where.append(f"status IN ({','.join('?' * len(status))})")
            params += list(status)
        if run_id is not None:
            where.append("run_id = ?")
            params.append(run_id)
        if kind:
            where.append(f"kind IN ({','.join('?' * len(kind))})")
            params += list(kind)
        sql = "SELECT * FROM jobs" + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY id"
        if limit:
            sql += f" DESC LIMIT {int(limit)}"
        rows = self._query(sql, tuple(params))
        return sorted(rows, key=lambda r: r.id)

    def latest_for_run(self, run_id: str, kinds: tuple[str, ...] = ("train", "resume")) -> JobRow | None:
        rows = self.list(run_id=run_id, kind=kinds)
        return rows[-1] if rows else None

    def run_dirs(self) -> dict[str, Path]:
        """run id -> folder, for every run the backend has created (they can live outside runs/)."""
        out: dict[str, Path] = {}
        for r in self._query("SELECT * FROM jobs WHERE kind = 'train' ORDER BY id", ()):
            out[r.run_id] = r.run_dir
        return out

    def _query(self, sql: str, params: tuple) -> list[JobRow]:
        with self._lock:
            rows = self._db.execute(sql, params).fetchall()
        return [JobRow(
            id=r["id"], kind=r["kind"], run_id=r["run_id"], run_dir=Path(r["run_dir"]), compute=r["compute"],
            status=r["status"], args=json.loads(r["args"] or "{}"), created=r["created"], started=r["started"],
            ended=r["ended"], pid=r["pid"], exit_code=r["exit_code"], stop_requested=bool(r["stop_requested"]),
            error=r["error"], log_path=Path(r["log_path"]) if r["log_path"] else None,
        ) for r in rows]
