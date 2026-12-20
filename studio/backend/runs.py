"""What the API says about a run: its folder's files (run.json, progress.json, eval.json, ...) plus its latest job.

Runs started from the command line show up too: every folder under runs/ with a config.yaml is a run.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from studio.backend.jobs import JobRow, JobStore
from studio.core.licenses import DESCRIPTION, needs_export_confirmation
from studio.inference.base import TRY_MEDIA
from studio.runner.progress import read_progress
from studio.runner.resume import run_is_busy

TERMINAL = ("finished", "failed", "stopped", "cancelled")


def read_json(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def find_runs(home: Path, store: JobStore) -> dict[str, Path]:
    """run id -> folder: the backend's runs plus any run folder in <home>/runs."""
    runs: dict[str, Path] = {}
    root = home / "runs"
    if root.is_dir():
        for d in sorted(root.iterdir()):
            if d.is_dir() and (d / "config.yaml").exists():
                runs[d.name] = d
    runs.update(store.run_dirs())
    return runs


def run_status(info: dict[str, Any], job: JobRow | None, run_dir: Path) -> tuple[str, str | None]:
    """(status, note). Statuses: queued, running, stopping, finished, failed, stopped, cancelled."""
    if job is not None and job.status == "queued":
        return "queued", None
    if job is not None and job.status == "running":
        return ("stopping", "Saving a checkpoint, then stopping.") if job.stop_requested else ("running", None)
    file_status = info.get("status")
    if file_status == "running":
        if run_is_busy(run_dir):
            return "running", "Started outside the app (command line)."
        return "stopped", "The training ended unexpectedly (power cut, crash or closed window). Resume continues it."
    if file_status:
        return file_status, None
    if job is not None:
        return job.status, None
    return "unknown", None


def exports_of(run_dir: Path) -> list[dict[str, Any]]:
    out = []
    for meta_file in sorted((run_dir / "export").glob("*/studio-onnx.json")):
        meta = read_json(meta_file) or {}
        out.append({"format": "onnx", "folder": str(meta_file.parent), "created": meta.get("created"),
                    "license_class": meta.get("license_class"), "check": meta.get("export", {}).get("check")})
    return out


# What each task's trained models can be tried on (Try it); the same tasks have a mistake analysis (Evaluate).


def run_view(run_id: str, run_dir: Path, store: JobStore, detail: bool = False) -> dict[str, Any]:
    info = read_json(run_dir / "run.json") or {}
    job = store.latest_for_run(run_id)
    status, note = run_status(info, job, run_dir)
    summary = (job.args.get("summary") if job else None) or {}
    model = info.get("model") or summary.get("model") or {}
    dataset = info.get("dataset") or summary.get("dataset") or {}
    lic = info.get("license_class") or summary.get("license_class")
    progress = read_progress(run_dir)
    if progress and status not in ("running", "stopping"):
        progress = {**progress, "eta_seconds": None}
    error = info.get("error") if status in ("failed", "stopped") else None
    if status in ("failed", "cancelled") and job is not None and job.error and not error:
        error = job.error
    view: dict[str, Any] = {
        "id": run_id,
        "name": info.get("name") or summary.get("name") or run_id,
        "status": status,
        "note": note,
        "created": (job.to_json()["created"] if job and job.kind == "train" else None) or info.get("started"),
        "started": info.get("started"),
        "finished": info.get("finished") if status in TERMINAL else None,
        "seconds": info.get("seconds"),
        "task": info.get("task") or summary.get("task"),
        "try_media": list(TRY_MEDIA.get(info.get("task") or summary.get("task"), ())),  # what Try it accepts
        "alert_settings": info.get("alert_settings"),  # video alert settings chosen in the video test, if any
        "model": {k: model.get(k) for k in ("id", "ref", "name", "plugin", "license") if k in model},
        "dataset": {k: dataset.get(k) for k in ("id", "name", "path", "license") if k in dataset},
        "compute": info.get("compute") or summary.get("compute"),
        "device": info.get("device"),
        "license_class": lic,
        "license": DESCRIPTION.get(lic) if lic else None,
        "export_needs_confirmation": needs_export_confirmation(lic) if lic else None,
        "preset": info.get("preset") or summary.get("preset"),
        "settings": info.get("settings") or summary.get("settings") or {},
        "subset": info.get("subset", summary.get("subset")),
        "classes": info.get("classes"),
        "extra_train": info.get("extra_train") or [],
        "start_from": info.get("start_from"),
        "path": run_dir.as_posix(),             # for "Train more from this model" (start_from)
        "progress": progress,
        "eval": info.get("eval"),
        "eval_split": info.get("eval_split"),
        "error": error,
        "can_stop": status in ("queued", "running"),
        "can_resume": status in ("stopped", "failed") and (run_dir / "config.yaml").exists()
                      and info.get("status") != "finished",
        "folder": str(run_dir),
    }
    if detail:
        view.update({
            "config_yaml": _read_text(run_dir / "config.yaml") or (job.args.get("config_yaml") if job else None),
            "warnings": info.get("warnings", summary.get("warnings", [])),
            "train": info.get("train"),
            "resumes": info.get("resumes", []),
            "versions": info.get("versions"),
            "alert_classes": info.get("alert_classes"),
            "evaluation": read_json(run_dir / "eval.json"),
            "exports": exports_of(run_dir),
            "jobs": [j.to_json() for j in store.list(run_id=run_id)],
        })
    return view


def read_metrics(run_dir: Path, since: int = 0) -> tuple[list[dict[str, Any]], int]:
    """Rows of metrics.jsonl after byte offset `since`, and the offset to ask from next time.
    A half-written last line is left for the next call."""
    path = run_dir / "metrics.jsonl"
    try:
        with path.open("rb") as f:
            f.seek(since)
            data = f.read()
    except OSError:
        return [], since
    rows, used = [], 0
    for line in data.splitlines(keepends=True):
        if not line.endswith(b"\n"):
            break
        used += len(line)
        try:
            rows.append(json.loads(line))
        except ValueError:
            pass
    return rows, since + used


def read_log(path: Path, since: int = 0) -> tuple[list[str], int]:
    """Complete lines of a log file after byte offset `since`, and the next offset."""
    try:
        with path.open("rb") as f:
            f.seek(since)
            data = f.read()
    except OSError:
        return [], since
    end = data.rfind(b"\n") + 1
    text = data[:end].decode("utf-8", errors="replace")
    return text.splitlines(), since + end


def compare(views: list[dict[str, Any]]) -> dict[str, Any]:
    """Side by side: metrics, and which settings differ (the Compare screen)."""
    metric_names: list[str] = []
    for v in views:
        for k in (v.get("eval") or {}):
            if k not in metric_names:
                metric_names.append(k)
    keys = sorted({k for v in views for k in (v.get("settings") or {})})
    rows = {k: [(v.get("settings") or {}).get(k) for v in views] for k in keys}
    differs = [k for k, vals in rows.items() if len({json.dumps(x, sort_keys=True) for x in vals}) > 1]
    for extra in ("subset", "preset", "classes", "extra_train", "start_from"):
        vals = [v.get(extra) for v in views]
        if len({json.dumps(x) for x in vals}) > 1:
            differs.append(extra)
    models = [v["model"].get("ref") for v in views]
    datasets = [v["dataset"].get("path") or v["dataset"].get("id") for v in views]
    return {
        "runs": [{"id": v["id"], "name": v["name"], "status": v["status"], "model": v["model"],
                  "dataset": v["dataset"], "eval": v.get("eval"), "eval_split": v.get("eval_split"),
                  "settings": v.get("settings"), "subset": v.get("subset"), "preset": v.get("preset"),
                  "classes": v.get("classes"), "extra_train": v.get("extra_train") or [],
                  "start_from": v.get("start_from"),
                  "seconds": v.get("seconds"), "license_class": v.get("license_class")} for v in views],
        "metrics": metric_names,
        "differs": differs + (["model"] if len(set(models)) > 1 else []) + (["dataset"] if len(set(datasets)) > 1 else []),
        "note": None if len({v.get("eval_split") for v in views if v.get("eval")}) <= 1
        else "These runs were scored on different splits, so their numbers aren't directly comparable.",
    }


def _read_text(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except OSError:
        return None
