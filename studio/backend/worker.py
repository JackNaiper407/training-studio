"""The worker: takes queued jobs and runs them on their compute instance, then records how they ended.

It runs in a background thread of the backend (one `tick()` every half second); tests call `tick()` directly.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Callable

from studio.backend.jobs import JobRow, JobStore
from studio.core.registry import Registry
from studio.plugins.compute import AdapterNotAvailable, ComputeAdapter, Job, load_adapter
from studio.runner.progress import request_stop
from studio.runner.resume import run_is_busy

# `studio train` exit codes (see cli.py): 0 finished, 3 stopped (Stop button), 130 Ctrl+C
STOPPED_CODES = (3, 130)


def log_tail(path: Path | None, lines: int = 200) -> list[str]:
    """The last `lines` lines of a job log."""
    if path is None or not path.exists():
        return []
    with path.open("r", encoding="utf-8", errors="replace") as f:
        text = f.read()[-200_000:]
    return text.splitlines()[-lines:]


def _last_session_problem(path: Path | None) -> str | None:
    """The useful error lines from the newest session in a log: what `studio` printed before it exited."""
    tail = log_tail(path, 400)
    starts = [i for i, line in enumerate(tail) if line.startswith("=== ")]
    session = tail[starts[-1] + 1:] if starts else tail
    session = [line for line in session if line.strip()]
    if not session:
        return None
    for i, line in enumerate(session):  # `studio` lists problems after a "(N problems):" line
        if "problem" in line and line.rstrip().endswith("):"):
            return " ".join(x.strip(" -") for x in session[i:i + 8])
    return session[-1].strip()


class Worker:
    def __init__(self, store: JobStore, registry: Callable[[], Registry], home: Path, registry_dir: Path,
                 adapter_factory: Callable = load_adapter, interval: float = 0.5):
        self.store = store
        self.registry = registry
        self.home = Path(home)
        self.registry_dir = Path(registry_dir)
        self.adapter_factory = adapter_factory
        self.interval = interval
        self._adapters: dict[str, ComputeAdapter] = {}
        self._jobs: dict[int, Job] = {}         # jobs this process started (the others are from before a restart)
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self._tick_lock = threading.Lock()

    # ------------------------------------------------------------------ adapters
    def adapter(self, compute_id: str) -> ComputeAdapter:
        """The adapter for a compute instance (made once). Raises AdapterNotAvailable."""
        if compute_id not in self._adapters:
            reg = self.registry()
            inst = reg.compute_instance(compute_id)
            if inst is None:
                raise AdapterNotAvailable(f"unknown compute '{compute_id}'")
            entry = reg.adapter(inst.adapter)
            if entry is None:
                raise AdapterNotAvailable(f"compute '{compute_id}' uses an unknown adapter '{inst.adapter}'")
            self._adapters[compute_id] = self.adapter_factory(entry, inst)
        return self._adapters[compute_id]

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        self.recover()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="studio-worker", daemon=True)
        self._thread.start()

    def shutdown(self) -> None:
        """Stop the loop. Running trainings get a stop request (they save a checkpoint and end, ready to resume);
        exports are ended."""
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=5)
        for job_id, job in list(self._jobs.items()):
            row = self.store.get(job_id)
            if row and row.status == "running":
                self.stop(job_id, force=job.kind == "export")

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.tick()
            except Exception as e:  # keep the worker alive; the problem shows on the job
                print(f"worker: {type(e).__name__}: {e}")
            self._stop.wait(self.interval)

    def recover(self) -> None:
        """After a backend restart: jobs marked running belong to processes this backend didn't start.
        Trainings that still hold their run lock are watched until they end; the rest are settled now."""
        for row in self.store.list(status=("running",)):
            if row.id in self._jobs:
                continue
            if row.kind in ("train", "resume") and run_is_busy(row.run_dir):
                continue  # still going; tick() settles it when the lock is released
            self._finish(row, None)

    # ------------------------------------------------------------------ the loop body
    def tick(self) -> None:
        with self._tick_lock:
            self._reap()
            self._start_queued()

    def _reap(self) -> None:
        for row in self.store.list(status=("running",)):
            job = self._jobs.get(row.id)
            if job is None:  # from before a restart: watch the run lock
                if not (row.kind in ("train", "resume") and run_is_busy(row.run_dir)):
                    self._finish(row, None)
                continue
            try:
                code = self.adapter(row.compute).poll(job)
            except AdapterNotAvailable:
                code = -1
            if code is not None:
                self._jobs.pop(row.id, None)
                self._finish(row, code)

    def _start_queued(self) -> None:
        running = self.store.list(status=("running",))
        for row in self.store.list(status=("queued",)):
            if any(r.run_id == row.run_id for r in running):
                continue  # one job per run at a time (e.g. an export waits for its training)
            try:
                adapter = self.adapter(row.compute)
            except AdapterNotAvailable as e:
                self.store.update(row.id, status="failed", ended=time.time(), error=str(e))
                continue
            if sum(1 for r in running if r.compute == row.compute) >= adapter.max_parallel:
                continue
            job = Job(row.id, row.kind, row.run_dir, self._command(row), self.home,
                      row.log_path or row.run_dir / f"{row.kind}.log", dict(row.args))
            try:
                adapter.start(job)
            except Exception as e:
                self.store.update(row.id, status="failed", ended=time.time(), error=f"couldn't start: {e}")
                continue
            self._jobs[row.id] = job
            started = self.store.update(row.id, status="running", started=time.time(), pid=job.info.get("pid"))
            running.append(started)

    def _command(self, row: JobRow) -> list[str]:
        reg = ["--registry", str(self.registry_dir)]
        if row.kind == "train":
            cfg = self.home / ".studio" / "configs" / f"job-{row.id}.yaml"
            cfg.parent.mkdir(parents=True, exist_ok=True)
            cfg.write_text(row.args["config_yaml"], encoding="utf-8")
            return ["train", str(cfg), "--run-dir", str(row.run_dir), "--no-progress", *reg]
        if row.kind == "resume":
            return ["train", "--resume", str(row.run_dir), "--no-progress", *reg]
        if row.kind == "export":
            cmd = ["export", str(row.run_dir), "--format", row.args["format"]]
            return cmd + (["--accept-license"] if row.args.get("accept_license") else [])
        raise ValueError(f"unknown job kind '{row.kind}'")

    def _finish(self, row: JobRow, code: int | None) -> None:
        """Record how a job ended. `code` None = the process wasn't ours to watch (backend restart)."""
        status, error = "failed", None
        if row.kind in ("train", "resume"):
            info = _read_json(row.run_dir / "run.json") or {}
            if code == 0:
                status = "finished"
            elif code in STOPPED_CODES or (row.stop_requested and code is not None):
                status = "stopped"  # includes a forced stop, which ends the process without a word
            elif code is None and info.get("status") in ("finished", "failed", "stopped"):
                status = info["status"]
            elif code is None:
                status = "stopped"  # ended without a word: power cut, crash, closed window
                error = "The training process ended unexpectedly; resume continues from the last checkpoint."
            if status == "failed":
                error = (info.get("error") if info.get("status") == "failed" else None) \
                    or _last_session_problem(row.log_path) or f"exit code {code}"
        elif row.kind == "export":
            if code == 0:
                status = "finished"
            elif row.stop_requested:
                status = "cancelled"
            else:
                error = _last_session_problem(row.log_path) or (
                    "The backend restarted while exporting; start the export again." if code is None
                    else f"exit code {code}")
        self.store.update(row.id, status=status, ended=time.time(), exit_code=code, error=error)

    # ------------------------------------------------------------------ actions
    def stop(self, job_id: int, force: bool = False) -> JobRow:
        """Queued: cancel. Running training: ask it to stop after saving a checkpoint (force: end it now).
        Running export: end it."""
        row = self.store.get(job_id)
        if row is None or not row.active:
            return row
        if row.status == "queued":
            return self.store.update(job_id, status="cancelled", ended=time.time())
        if row.kind in ("train", "resume"):
            request_stop(row.run_dir)
        job = self._jobs.get(job_id)
        if job is not None and (force or row.kind == "export"):
            try:
                self.adapter(row.compute).kill(job)
            except AdapterNotAvailable:
                pass
        return self.store.update(job_id, stop_requested=1)


def _read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
