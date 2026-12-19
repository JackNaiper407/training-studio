"""The standalone training runner: `studio train config.yaml` (CLAUDE.md §3, D5, D7).

Runs the same on a laptop, a GPU server, Kaggle or the cloud: it needs only a config, the registry and the data.
Each run gets its own folder:

    runs/<name>-<YYYYmmdd-HHMMSS>/
      config.yaml     the config as given (re-run it with `studio train`)
      run.json        status, resolved settings, device, license, library versions, timings
      metrics.jsonl   training losses per step
      model/          the best epoch's weights + preprocessing (loadable again)
      eval.json       scores on the held-out test split (or valid, if there's no test split)
      LICENSE-NOTE.txt  the model's and dataset's licenses, and the resulting class
"""

from __future__ import annotations

import json
import platform
import time
import traceback
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from studio.core.config import ConfigError, ResolvedRun, RunConfig, dump_run_config, load_run_config, resolve_run
from studio.core.licenses import DESCRIPTION
from studio.core.registry import Registry, load_registry


@dataclass
class RunResult:
    run_dir: Path
    status: str                     # finished | failed
    eval: dict[str, Any] | None = None
    error: str | None = None
    warnings: list[str] = field(default_factory=list)


SUPPORTED_FORMATS = {"COCO JSON"}  # dataset readers available so far; more come with their tasks


def _versions() -> dict[str, str]:
    import importlib.metadata as md

    out = {"python": platform.python_version(), "os": f"{platform.system()} {platform.release()}"}
    for pkg in ("torch", "torchvision", "transformers", "torchmetrics", "training-studio"):
        try:
            out[pkg] = md.version(pkg)
        except md.PackageNotFoundError:
            pass
    return out


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.write_text(json.dumps(data, indent=2, default=str) + "\n", encoding="utf-8")


def _license_note(run: ResolvedRun) -> str:
    lic = run.license_class
    return (
        f"Model   : {run.model.name} ({run.model.ref}): {run.model.license} [{run.model.license_class}]\n"
        f"Dataset : {run.dataset.name}: {run.dataset.license} [{run.dataset.license_class}]\n"
        f"Result  : {lic} ({DESCRIPTION[lic]})\n\n"
        "The trained model inherits the more restrictive of the two (CLAUDE.md D3).\n"
        "Keep the licenses and attribution notices of the model, the dataset and the libraries you ship.\n"
    )


def prepare(config: str | Path | RunConfig, registry: Registry | None = None) -> ResolvedRun:
    """Load and check everything that can be checked before any heavy work. Raises ConfigError."""
    cfg = config if isinstance(config, RunConfig) else load_run_config(config)
    run = resolve_run(cfg, registry or load_registry())

    problems = []
    if not run.dataset.path:
        problems.append("data_path: not set. Point it at the dataset folder (train/, valid/, test/).")
    elif not Path(run.dataset.path).is_dir():
        problems.append(f"data_path: folder not found: {run.dataset.path} (relative paths start from {Path.cwd()})")
    if run.dataset.format not in SUPPORTED_FORMATS:
        problems.append(f"dataset format '{run.dataset.format}' can't be read yet; supported: {sorted(SUPPORTED_FORMATS)}")
    if problems:
        raise ConfigError(problems)
    return run


def train(
    config: str | Path | RunConfig,
    registry: Registry | None = None,
    log: Callable[[str], None] = print,
    progress: bool = True,
) -> RunResult:
    """Train, evaluate and save one run, on this machine. Config problems raise ConfigError before anything
    is written; failures during training are recorded in run.json and returned as status 'failed'.

    The config's `compute` is recorded but not acted on here: sending a run to another machine is the
    backend's job (Step 4), and on that machine it runs this same function."""
    from studio.data.coco import summarize
    from studio.plugins.frameworks import RunContext, load_framework
    from studio.runner.device import describe, resolve_device
    from studio.runner.tracking import make_tracker

    run = prepare(config, registry)
    cfg = run.config
    framework = load_framework(run.plugin)       # fails early if the plug-in can't train
    device = resolve_device(cfg.device)
    data_root = Path(run.dataset.path)
    data = summarize(data_root)                  # raises DataError for a broken dataset

    name = cfg.name or f"{run.model.id or 'model'}-{run.dataset.id or 'data'}"
    run_dir = Path(cfg.output_dir) / f"{name}-{datetime.now():%Y%m%d-%H%M%S}"
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "config.yaml").write_text(dump_run_config(cfg), encoding="utf-8")
    (run_dir / "LICENSE-NOTE.txt").write_text(_license_note(run), encoding="utf-8")

    hw = describe(device)
    info: dict[str, Any] = {
        "status": "running",
        "name": name,
        "started": datetime.now().isoformat(timespec="seconds"),
        "task": run.task.id,
        "model": {"id": run.model.id, "ref": run.model.ref, "plugin": run.plugin.id, "license": run.model.license},
        "dataset": {"id": run.dataset.id, "path": str(data_root), "license": run.dataset.license,
                    "splits": data.splits, "classes": data.classes},
        "license_class": run.license_class,
        "compute": run.compute.id,
        "device": {"type": hw.device, "name": hw.name, "memory_gb": hw.memory_gb},
        "preset": cfg.preset,
        "settings": run.settings,
        "subset": cfg.subset,
        "seed": cfg.seed,
        "versions": _versions(),
    }
    warnings = list(run.warnings) + data.warnings
    info["warnings"] = warnings
    _write_json(run_dir / "run.json", info)

    tracker, notes = make_tracker(cfg.tracking, run_dir, experiment=cfg.project or run.task.id, run_name=name,
                                  workdir=Path.cwd())
    log(f"Run folder : {run_dir}")
    log(f"Device     : {hw.device} ({hw.name})")
    log(f"Model      : {run.model.name} ({run.model.ref})")
    log(f"Dataset    : {data_root}  " + ", ".join(f"{k} {v['images']}" for k, v in data.splits.items()))
    for n in notes:
        log(n)
    for w in warnings:
        log(f"! {w}")

    from transformers import set_seed  # every framework plug-in so far uses torch; seed it all once here

    set_seed(cfg.seed)
    tracker.log_params({"task": run.task.id, "model": run.model.ref, "dataset": str(data_root), "device": device,
                        "preset": cfg.preset, "subset": cfg.subset, **run.settings})
    ctx = RunContext(run, run_dir, data_root, device, tracker, log, progress)
    t0 = time.time()
    status, error, result = "failed", None, None
    try:
        trained = framework.train(ctx)
        info["train"] = {"seconds": round(time.time() - t0, 1), "labels": trained.labels, **trained.info}
        split = "test" if "test" in data.splits else "valid"
        log(f"Evaluating on the {split} split ...")
        t1 = time.time()
        result = framework.evaluate(ctx, trained.model_dir, split)
        result["seconds"] = round(time.time() - t1, 1)
        if split != "test":
            result["note"] = "No test split: scored on the validation split, which was also used to pick the best epoch."
        _write_json(run_dir / "eval.json", result)
        tracker.log_metrics({f"{split}_{k}": v for k, v in result["metrics"].items() if v is not None})
        tracker.log_artifact(run_dir / "eval.json")
        info.update(status="finished", eval=result["metrics"], eval_split=split)
        status = "finished"
    except KeyboardInterrupt:
        status = "stopped"
        info.update(status="stopped", error="stopped by the user")
        raise
    except Exception as e:  # recorded in run.json so the backend/UI can show it
        error = f"{type(e).__name__}: {e}"
        info.update(status="failed", error=error, traceback=traceback.format_exc())
        log(f"Run failed: {error}")
    finally:
        info["finished"] = datetime.now().isoformat(timespec="seconds")
        info["seconds"] = round(time.time() - t0, 1)
        _write_json(run_dir / "run.json", info)
        tracker.log_artifact(run_dir / "run.json")
        tracker.finish(status)

    return RunResult(run_dir, status, result, error, warnings)
