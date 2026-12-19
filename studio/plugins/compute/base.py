"""The contract every compute adapter implements. The backend's worker only talks to this."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from studio.core.registry import Adapter, ComputeInstance


@dataclass
class Job:
    """One unit of work for an adapter: run `command` (a `studio ...` command line, without the program name)
    for run folder `run_dir`, writing its output to `log_path`."""

    id: int
    kind: str                 # train | resume | export
    run_dir: Path
    command: list[str]
    cwd: Path                 # relative data paths in configs start here
    log_path: Path
    info: dict[str, Any] = field(default_factory=dict)


class ComputeAdapter(ABC):
    """Starts, watches and stops jobs on one compute instance."""

    max_parallel: int = 1     # jobs at once on one instance
    this_machine: bool = False  # True: runs where the backend runs (its hardware is detected, not configured)
    # False: the work goes on elsewhere when the backend closes (Kaggle); True: trainings are asked to stop.
    stops_with_backend: bool = True

    def __init__(self, entry: Adapter, instance: ComputeInstance):
        self.entry = entry
        self.instance = instance

    def hardware(self) -> dict[str, Any]:
        """What the instance offers, for the Compute screen and estimates. Default: the registry values."""
        return {"accelerator": self.instance.gpu, "accelerator_memory_gb": self.instance.vram or None}

    @abstractmethod
    def start(self, job: Job) -> None:
        """Start the job and return without waiting."""

    @abstractmethod
    def poll(self, job: Job) -> int | None:
        """The job's exit code once it has ended, None while it runs."""

    @abstractmethod
    def kill(self, job: Job) -> None:
        """End the job now. (A graceful stop goes through the run folder's .stop file instead.)"""

    def running(self) -> list[int]:
        """Ids of jobs this adapter started that are still running."""
        return []
