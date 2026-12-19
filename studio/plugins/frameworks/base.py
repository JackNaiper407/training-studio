"""The contract every framework plug-in implements. The runner only talks to this."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from studio.core.config import ResolvedRun
from studio.core.registry import FrameworkPlugin
from studio.runner.tracking import Tracker


@dataclass
class RunContext:
    run: ResolvedRun        # the checked config, with every setting filled in
    run_dir: Path           # this run's output folder
    data_root: Path         # dataset folder
    device: str             # cuda | mps | cpu (already resolved)
    tracker: Tracker
    log: Callable[[str], None] = print
    progress: bool = True   # show progress bars (off in tests and in the backend's worker)
    resume_from: Path | None = None  # a checkpoint folder to continue from (`studio train --resume`)

    @property
    def settings(self) -> dict[str, Any]:
        return self.run.settings


@dataclass
class TrainResult:
    model_dir: Path                      # a folder the plug-in can load again for evaluate/predict/export
    labels: list[str]
    info: dict[str, Any] = field(default_factory=dict)  # anything worth keeping in run.json


class Framework(ABC):
    """One per registry plug-in entry. Train and evaluate one task at a time; refuse the rest clearly."""

    def __init__(self, entry: FrameworkPlugin):
        self.entry = entry

    @abstractmethod
    def train(self, ctx: RunContext) -> TrainResult:
        """Train on ctx.data_root's train split, pick the best epoch on its valid split, save to ctx.run_dir."""

    @abstractmethod
    def evaluate(self, ctx: RunContext, model_dir: Path, split: str) -> dict[str, Any]:
        """Score a trained model on `split`. Returns {"metrics": {name: value}, ...}; metric names follow the task's
        `metrics` list in registry/tasks.json so the Evaluate and Compare screens can show them."""
