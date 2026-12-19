"""Live progress and stop requests, shared through the run folder so any process can read or write them.

    progress.json   written by the runner while it works: phase, step / total, epoch, time left
    .stop           created by whoever wants the run to stop (the backend's Stop button). The runner saves a
                    checkpoint at the current step and ends with status "stopped", so Resume loses nothing.

Files instead of sockets: the runner stays standalone (CLAUDE.md §3), and the same files work for a run started
from the command line, from the backend, or on another machine whose run folder is synced back.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

PROGRESS_FILE = "progress.json"
STOP_FILE = ".stop"

# phase: preparing -> training -> evaluating -> done | stopped | failed
PHASES = ("preparing", "training", "evaluating", "done", "stopped", "failed")


class ProgressWriter:
    """Writes progress.json at most every `min_interval` seconds (phase changes are always written).

    The time left is estimated from this session's own speed, so a resumed run doesn't count the steps it
    skipped over."""

    def __init__(self, run_dir: Path, min_interval: float = 1.0):
        self.path = Path(run_dir) / PROGRESS_FILE
        self.min_interval = min_interval
        self.state: dict[str, Any] = {}
        self._last_write = 0.0
        self._session: tuple[int, float] | None = None  # (first step seen, time) for the speed estimate

    def update(self, force: bool = False, **fields: Any) -> None:
        phase_changed = "phase" in fields and fields["phase"] != self.state.get("phase")
        self.state.update({k: v for k, v in fields.items()})
        step, total = self.state.get("step"), self.state.get("total_steps")
        now = time.time()
        if self.state.get("phase") == "training" and isinstance(step, int):
            if self._session is None:
                self._session = (step, now)
            first, t0 = self._session
            done_here = step - first
            if done_here > 0 and total:
                per_step = (now - t0) / done_here
                self.state["seconds_per_step"] = round(per_step, 3)
                self.state["eta_seconds"] = round(per_step * max(0, total - step))
        if total:
            self.state["percent"] = round(100 * min(step or 0, total) / total, 1)
        if not (force or phase_changed or now - self._last_write >= self.min_interval):
            return
        self.state["updated"] = round(now, 3)
        self._last_write = now
        _write_atomic(self.path, self.state)


def _write_atomic(path: Path, data: dict[str, Any]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(json.dumps(data), encoding="utf-8")
        os.replace(tmp, path)
    except OSError:
        # On Windows the replace fails while a reader has the file open; the next update will try again.
        pass


def read_progress(run_dir: Path) -> dict[str, Any] | None:
    try:
        return json.loads((Path(run_dir) / PROGRESS_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def request_stop(run_dir: Path) -> None:
    """Ask the run to stop. Works before the run has started too (the folder may not exist yet)."""
    Path(run_dir).mkdir(parents=True, exist_ok=True)
    (Path(run_dir) / STOP_FILE).write_text(time.strftime("%Y-%m-%dT%H:%M:%S"), encoding="utf-8")


def stop_requested(run_dir: Path) -> bool:
    return (Path(run_dir) / STOP_FILE).exists()


def clear_stale_stop(run_dir: Path) -> None:
    """Remove a stop request left by an earlier session of this run (one that crashed or lost power before acting
    on it; a session that handles a stop deletes it). A request is stale when it is no newer than that session's
    last progress update. Clock time isn't used: Windows timestamps tick in ~15 ms steps, and a request made while
    Python was still starting up is older than any time the runner could take, yet meant for this session."""
    path = Path(run_dir) / STOP_FILE
    try:
        if path.stat().st_mtime <= (Path(run_dir) / PROGRESS_FILE).stat().st_mtime:
            path.unlink()
    except FileNotFoundError:  # no stop request, or no earlier session (a new run): keep what's there
        pass


def clear_stop(run_dir: Path) -> None:
    try:
        (Path(run_dir) / STOP_FILE).unlink()
    except FileNotFoundError:
        pass
