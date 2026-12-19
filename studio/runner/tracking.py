"""Experiment tracking. Every run writes metrics.jsonl in its own folder; MLflow is added when installed.

MLflow (optional extra: `uv sync --extra tracking`) stores runs in ./mlflow.db and files in ./mlartifacts,
unless MLFLOW_TRACKING_URI points somewhere else (e.g. a shared MLflow server, CLAUDE.md D5).
Browse them with:  uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
"""

from __future__ import annotations

import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any


class Tracker:
    """Base tracker: does nothing. Subclasses log somewhere."""

    def log_params(self, params: dict[str, Any]) -> None: ...
    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None: ...
    def log_artifact(self, path: Path) -> None: ...
    def finish(self, status: str = "finished") -> None: ...
    def ids(self) -> dict[str, str]:
        """Ids worth keeping in run.json, so a resumed run continues the same tracking record."""
        return {}


def _clean(metrics: dict[str, Any]) -> dict[str, float]:
    out = {}
    for k, v in metrics.items():
        try:
            f = float(v)
        except (TypeError, ValueError):
            continue
        if math.isfinite(f):
            out[k] = f
    return out


def mlflow_name(key: str) -> str:
    """MLflow accepts letters, digits, _ - . / and spaces in metric names; class and metric names
    can hold anything (e.g. "F1 (macro)"). Spaces and slashes become _ as well, to keep names flat."""
    name = re.sub(r"[^A-Za-z0-9_.-]+", "_", key).strip("_")
    return name or "metric"


class JsonlTracker(Tracker):
    """One JSON object per line: {"step": .., "time": .., "loss": ..}. Easy to read from the backend/UI."""

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        row = {"step": step, "time": round(time.time(), 3), **_clean(metrics)}
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")


class MlflowTracker(Tracker):
    def __init__(self, experiment: str, run_name: str, workdir: Path, run_id: str | None = None):
        import mlflow

        self.mlflow = mlflow
        if not os.environ.get("MLFLOW_TRACKING_URI"):
            mlflow.set_tracking_uri("sqlite:///" + (workdir / "mlflow.db").resolve().as_posix())
            if mlflow.get_experiment_by_name(experiment) is None:
                mlflow.create_experiment(experiment, artifact_location=(workdir / "mlartifacts").resolve().as_uri())
        mlflow.set_experiment(experiment)
        self.run = None
        if run_id:  # resuming: continue the same MLflow run if this machine's store has it
            try:
                self.run = mlflow.start_run(run_id=run_id)
            except Exception:
                self.run = None
        if self.run is None:
            self.run = mlflow.start_run(run_name=run_name)

    def ids(self) -> dict[str, str]:
        return {"mlflow_run_id": self.run.info.run_id}

    def log_params(self, params: dict[str, Any]) -> None:
        self.mlflow.log_params({k: str(v)[:500] for k, v in params.items()})

    def log_metrics(self, metrics: dict[str, float], step: int | None = None) -> None:
        clean = {mlflow_name(k): v for k, v in _clean(metrics).items()}
        if not clean:
            return
        try:
            self.mlflow.log_metrics(clean, step=step)
        except Exception as e:  # metrics.jsonl has every number; a tracking hiccup must not fail the run
            print(f"Warning: MLflow didn't take these metrics ({type(e).__name__}: {e})", file=sys.stderr)

    def log_artifact(self, path: Path) -> None:
        if path.is_dir():
            self.mlflow.log_artifacts(str(path), artifact_path=path.name)
        else:
            self.mlflow.log_artifact(str(path))

    def finish(self, status: str = "finished") -> None:
        self.mlflow.end_run(status="FINISHED" if status == "finished" else "FAILED")


class MultiTracker(Tracker):
    def __init__(self, trackers: list[Tracker]):
        self.trackers = trackers

    def log_params(self, params):
        for t in self.trackers:
            t.log_params(params)

    def log_metrics(self, metrics, step=None):
        for t in self.trackers:
            t.log_metrics(metrics, step)

    def log_artifact(self, path):
        for t in self.trackers:
            t.log_artifact(path)

    def finish(self, status="finished"):
        for t in self.trackers:
            t.finish(status)

    def ids(self):
        out = {}
        for t in self.trackers:
            out.update(t.ids())
        return out


def mlflow_installed() -> bool:
    try:
        import mlflow  # noqa: F401
    except ImportError:
        return False
    return True


def make_tracker(mode: str, run_dir: Path, experiment: str, run_name: str, workdir: Path,
                 ids: dict[str, str] | None = None) -> tuple[Tracker, list[str]]:
    """Returns the tracker and notes for the log. `mode` is the config's `tracking:` value."""
    trackers: list[Tracker] = [JsonlTracker(run_dir / "metrics.jsonl")]
    notes: list[str] = []
    if mode == "mlflow" and not mlflow_installed():
        raise RuntimeError("tracking: mlflow was requested, but MLflow isn't installed. Run: uv sync --extra tracking")
    if mode in ("auto", "mlflow") and mlflow_installed():
        trackers.append(MlflowTracker(experiment, run_name, workdir, run_id=(ids or {}).get("mlflow_run_id")))
        notes.append("Tracking: MLflow (browse with: uv run mlflow ui --backend-store-uri sqlite:///mlflow.db)")
    elif mode == "auto":
        notes.append("Tracking: metrics.jsonl only (install MLflow with: uv sync --extra tracking)")
    return MultiTracker(trackers), notes
