"""Run jobs on this machine, as separate `studio` processes (so a crash can't take the backend down)."""

from __future__ import annotations

import os
import subprocess
import sys
from datetime import datetime
from typing import Any

from studio.plugins.compute.base import ComputeAdapter, Job


class LocalAdapter(ComputeAdapter):
    max_parallel = 1  # one training at a time: a second one would only make both slower
    this_machine = True

    def __init__(self, entry, instance):
        super().__init__(entry, instance)
        self._procs: dict[int, subprocess.Popen] = {}
        self._logs: dict[int, Any] = {}
        self._hw: dict[str, Any] | None = None

    def hardware(self) -> dict[str, Any]:
        if self._hw is None:
            from studio.runner.device import system_info

            self._hw = system_info()
        return self._hw

    def start(self, job: Job) -> None:
        job.log_path.parent.mkdir(parents=True, exist_ok=True)
        log = job.log_path.open("a", encoding="utf-8")
        log.write(f"\n=== {datetime.now():%Y-%m-%d %H:%M:%S} job {job.id} ({job.kind}): studio {' '.join(job.command)}\n")
        log.flush()
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
        kwargs: dict[str, Any] = {}
        if os.name == "nt":
            # Own process group: Ctrl+C in the backend's console doesn't hit the job; the backend stops it cleanly.
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP | getattr(subprocess, "CREATE_NO_WINDOW", 0)
        else:
            kwargs["start_new_session"] = True
        try:
            proc = subprocess.Popen([sys.executable, "-m", "studio.cli", *job.command], cwd=job.cwd, env=env,
                                    stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **kwargs)
        except OSError:
            log.close()
            raise
        self._procs[job.id] = proc
        self._logs[job.id] = log
        job.info["pid"] = proc.pid

    def poll(self, job: Job) -> int | None:
        proc = self._procs.get(job.id)
        if proc is None:
            return None
        code = proc.poll()
        if code is not None:
            self._procs.pop(job.id, None)
            log = self._logs.pop(job.id, None)
            if log:
                log.close()
        return code

    def kill(self, job: Job) -> None:
        proc = self._procs.get(job.id)
        if proc is not None and proc.poll() is None:
            proc.kill()

    def running(self) -> list[int]:
        return [i for i, p in self._procs.items() if p.poll() is None]
