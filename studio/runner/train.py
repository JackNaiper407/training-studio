"""The standalone training runner: `studio train config.yaml` (CLAUDE.md §3, D5, D7).

Runs the same on a laptop, a GPU server, Kaggle or the cloud: it needs only a config, the registry and the data.
Each run gets its own folder:

    runs/<name>-<YYYYmmdd-HHMMSS>/
      config.yaml     the config as given (re-run it with `studio train`)
      run.json        status, resolved settings, device, license, library versions, timings
      metrics.jsonl   training losses per step
      model/          the best epoch's weights + preprocessing (loadable again)
      eval.json       scores on the held-out test split (or valid, if there's no test split)
      checkpoints/    one per epoch while training (for --resume); removed when the run finishes
      progress.json   live progress: phase, step of total, epoch, time left (read by the backend/UI)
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
from studio.core.licenses import DESCRIPTION, worst
from studio.core.registry import Registry, load_registry
from studio.data import SUPPORTED_FORMATS


@dataclass
class RunResult:
    run_dir: Path
    status: str                     # finished | failed | stopped
    eval: dict[str, Any] | None = None
    error: str | None = None
    warnings: list[str] = field(default_factory=list)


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


def prepare(config: str | Path | RunConfig, registry: Registry | None = None, base: Path | None = None) -> ResolvedRun:
    """Load and check everything that can be checked before any heavy work. Raises ConfigError.
    Relative data paths start from `base` (default: the current folder)."""
    cfg = config if isinstance(config, RunConfig) else load_run_config(config)
    run = resolve_run(cfg, registry or load_registry())

    problems = []
    base = Path(base) if base else Path.cwd()
    if not run.dataset.path:
        problems.append("data_path: not set. Point it at the dataset folder (train/, valid/, test/).")
    elif not (base / run.dataset.path).is_dir():
        problems.append(f"data_path: folder not found: {run.dataset.path} (relative paths start from {base})")
    if run.dataset.format not in SUPPORTED_FORMATS:
        problems.append(f"dataset format '{run.dataset.format}' can't be read yet; supported: {sorted(SUPPORTED_FORMATS)}")
    for i, extra in enumerate(cfg.extra_train):
        if not (base / extra.path).is_dir():
            problems.append(f"extra_train[{i}]: folder not found: {extra.path} (relative paths start from {base})")
    if cfg.start_from:
        problems += _check_start_from(run, base / cfg.start_from)
    if problems:
        raise ConfigError(problems)
    return run


def _check_start_from(run: ResolvedRun, folder: Path) -> list[str]:
    """`start_from` must be a finished run of the same model and task; its license class carries over."""
    where = f"start_from: {run.config.start_from}"
    try:
        prev = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return [f"{where}: not a run folder (no readable run.json)"]
    if prev.get("status") != "finished" or not (folder / "model" / "config.json").is_file():
        return [f"{where}: that run hasn't finished, so it has no trained model to start from"]
    if prev.get("task") != run.task.id:
        return [f"{where}: that run is a '{prev.get('task')}' model, not '{run.task.id}'"]
    prev_model = prev.get("model") or {}
    same_id = bool(prev_model.get("id")) and prev_model.get("id") == run.model.id
    same_ref = bool(prev_model.get("ref")) and prev_model.get("ref") == run.model.ref
    if prev_model.get("plugin") != run.plugin.id or not (same_id or same_ref):
        return [f"{where}: that run trained '{prev_model.get('name') or prev_model.get('id') or prev_model.get('ref')}'; "
                f"set model to the same one (the trained weights only fit that architecture)"]
    prev_lic = prev.get("license_class", "grey")
    if worst(run.license_class, prev_lic) != run.license_class:
        run.license_class = worst(run.license_class, prev_lic)
        run.warnings.append(f'The run it starts from is marked "{prev_lic}", so this run is too.')
    return []


def _resume_info(run_dir: Path) -> dict[str, Any]:
    """Check that `run_dir` is a run that can be resumed and return its run.json."""
    if not (run_dir / "config.yaml").is_file():
        raise ConfigError([f"{run_dir}: not a run folder (no config.yaml). Give the folder `studio train` made, "
                           "e.g. runs/<name>-<date>-<time>."])
    try:
        prev = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        prev = {}  # run.json can be missing or half-written after a power cut; config.yaml is enough
    if prev.get("status") == "finished":
        raise ConfigError([f"{run_dir}: this run already finished; its scores are in eval.json. "
                           "To train again, run its config.yaml as a new run."])
    return prev


def train(
    config: str | Path | RunConfig | None = None,
    registry: Registry | None = None,
    log: Callable[[str], None] = print,
    progress: bool = True,
    resume: str | Path | None = None,
    run_dir: str | Path | None = None,
) -> RunResult:
    """Train, evaluate and save one run, on this machine. Config problems raise ConfigError before anything
    is written; failures during training are recorded in run.json and returned as status 'failed'.

    `resume` is the folder of a run that stopped partway (power cut, crash, Ctrl+C). Training continues from its
    newest complete checkpoint, in the same folder and with the same config; give no `config` then.

    `run_dir` names the new run's folder instead of <output_dir>/<name>-<date>-<time> (the backend picks it, so it
    can show the run before it starts). It must not hold a run already.

    Training stops cleanly when a `.stop` file appears in the run folder (see runner/progress.py): a checkpoint
    is saved at that step and the result has status "stopped", ready for `resume`.

    The config's `compute` is recorded but not acted on here: sending a run to another machine is the
    backend's job (Step 4), and on that machine it runs this same function."""
    from studio.data import summarize
    from studio.plugins.frameworks import load_framework
    from studio.runner.device import resolve_device
    from studio.runner.resume import RunLock

    if (config is None) == (resume is None):
        raise ValueError("give either a config (new run) or resume=<run folder>, not both")
    if resume is not None and run_dir is not None:
        raise ValueError("run_dir is for new runs; a resumed run continues in its own folder")
    if run_dir is not None and (Path(run_dir) / "config.yaml").exists():
        raise ConfigError([f"{run_dir}: already holds a run. Continue it with --resume, or pick a new folder."])
    prev: dict[str, Any] = {}
    if resume is not None:
        resume = Path(resume)
        prev = _resume_info(resume)
        config = resume / "config.yaml"

    run = prepare(config, registry)
    cfg = run.config
    framework = load_framework(run.plugin)       # fails early if the plug-in can't train
    device = resolve_device(cfg.device)
    data_root = Path(run.dataset.path)
    data = summarize(data_root, run.dataset.format)  # raises DataError for a broken dataset

    if resume is None:
        name = cfg.name or f"{run.model.id or 'model'}-{run.dataset.id or 'data'}"
        if run_dir is None:
            stem = Path(cfg.output_dir) / f"{name}-{datetime.now():%Y%m%d-%H%M%S}"
            run_dir, n = stem, 1
            while True:  # two runs of one config started in the same second get -2, -3, ... (like the backend)
                try:
                    run_dir.mkdir(parents=True, exist_ok=False)
                    break
                except FileExistsError:
                    n += 1
                    run_dir = stem.with_name(f"{stem.name}-{n}")
        else:
            run_dir = Path(run_dir)
            run_dir.mkdir(parents=True, exist_ok=True)  # the backend may have made it, for the log file
    else:
        run_dir = resume
        name = prev.get("name") or run_dir.name
    lock = RunLock(run_dir).acquire()            # raises RunBusy if another process is training into it

    try:
        return _train_locked(run, framework, device, data, run_dir, name, prev, resume is not None, log, progress)
    finally:
        lock.release()


def _train_locked(run: ResolvedRun, framework, device: str, data, run_dir: Path, name: str, prev: dict[str, Any],
                  resuming: bool, log: Callable[[str], None], progress: bool) -> RunResult:
    from studio.plugins.frameworks import RunContext, StopRequested
    from studio.runner.device import describe
    from studio.runner.progress import ProgressWriter, clear_stale_stop, clear_stop, stop_requested
    from studio.runner.resume import checkpoint_step, find_checkpoint, trim_metrics
    from studio.runner.tracking import make_tracker

    cfg = run.config
    data_root = Path(run.dataset.path)
    clear_stale_stop(run_dir)  # before this session writes progress.json
    prog = ProgressWriter(run_dir)
    prog.update(force=True, phase="preparing", step=None, total_steps=None, eta_seconds=None)
    ckpt = None
    if resuming:
        ckpt = find_checkpoint(run_dir / "checkpoints", log)
        from_step = checkpoint_step(ckpt) if ckpt else 0
        trim_metrics(run_dir / "metrics.jsonl", from_step)
        if ckpt is None:
            log("No complete checkpoint yet (the run stopped during its first epoch): training starts over "
                "in the same folder.")
    else:
        (run_dir / "config.yaml").write_text(dump_run_config(cfg), encoding="utf-8")
    (run_dir / "LICENSE-NOTE.txt").write_text(_license_note(run), encoding="utf-8")

    hw = describe(device)
    info: dict[str, Any] = dict(prev)
    for stale in ("error", "traceback", "finished", "eval", "eval_split", "train"):
        info.pop(stale, None)
    info.update({
        "status": "running",
        "name": name,
        "started": prev.get("started") or datetime.now().isoformat(timespec="seconds"),
        "task": run.task.id,
        "model": {"id": run.model.id, "ref": run.model.ref, "plugin": run.plugin.id, "license": run.model.license},
        "dataset": {"id": run.dataset.id, "path": data_root.as_posix(), "format": run.dataset.format,
                    "license": run.dataset.license,
                    "splits": data.splits, "classes": data.classes},
        "license_class": run.license_class,
        "alert_classes": run.dataset.alert_classes,
        "compute": run.compute.id,
        "device": {"type": hw.device, "name": hw.name, "memory_gb": hw.memory_gb},
        "preset": cfg.preset,
        "settings": run.settings,
        "subset": cfg.subset,
        "classes": cfg.classes,                      # None = every class of the dataset
        "extra_train": [x.model_dump(by_alias=True, exclude_none=True) for x in cfg.extra_train],
        "start_from": cfg.start_from,                # the run whose trained model this one began from
        "seed": cfg.seed,
        "versions": _versions(),
    })
    warnings = list(run.warnings) + data.warnings
    if resuming:
        old_splits = (prev.get("dataset") or {}).get("splits")
        if old_splits and old_splits != data.splits:
            warnings.append("The dataset has changed since this run started; the resumed training uses it as it "
                            "is now.")
        info.setdefault("resumes", []).append({
            "time": datetime.now().isoformat(timespec="seconds"),
            "from_step": checkpoint_step(ckpt) if ckpt else 0,
            "checkpoint": ckpt.name if ckpt else None,
            "device": hw.device,
        })
    info["warnings"] = warnings
    _write_json(run_dir / "run.json", info)

    tracker, notes = make_tracker(cfg.tracking, run_dir, experiment=cfg.project or run.task.id, run_name=name,
                                  workdir=Path.cwd(), ids=prev.get("tracking"))
    info["tracking"] = tracker.ids()
    _write_json(run_dir / "run.json", info)
    log(f"Run folder : {run_dir}" + ("  (resumed)" if resuming else ""))
    log(f"Device     : {hw.device} ({hw.name})")
    log(f"Model      : {run.model.name} ({run.model.ref})")
    log(f"Dataset    : {data_root}  " + ", ".join(f"{k} {v['images']}" for k, v in data.splits.items()))
    for n in notes:
        log(n)
    for w in warnings:
        log(f"! {w}")

    from transformers import set_seed  # every framework plug-in so far uses torch; seed it all once here

    set_seed(cfg.seed)
    if not progress:  # log files (the backend's worker): no download / weight-loading bars either
        from transformers.utils import logging as hf_logging

        hf_logging.disable_progress_bar()
        try:
            from huggingface_hub.utils import disable_progress_bars

            disable_progress_bars()
        except ImportError:
            pass
    if not resuming:
        tracker.log_params({"task": run.task.id, "model": run.model.ref, "dataset": str(data_root), "device": device,
                            "preset": cfg.preset, "subset": cfg.subset, **run.settings})
    ctx = RunContext(run, run_dir, data_root, device, tracker, log, progress, resume_from=ckpt,
                     report=prog.update, stop_requested=lambda: stop_requested(run_dir))
    t0 = time.time()
    earlier = float(prev.get("seconds") or 0)  # time spent before a stop or failure (unknown after a power cut)
    status, error, result = "failed", None, None
    try:
        trained = framework.train(ctx)
        info["train"] = {"seconds": round(time.time() - t0, 1), "labels": trained.labels, **trained.info}
        split = "test" if "test" in data.splits else "valid"
        log(f"Evaluating on the {split} split ...")
        prog.update(force=True, phase="evaluating", eta_seconds=None)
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
    except StopRequested as e:
        status = "stopped"
        info.update(status="stopped", error=f"{e}; continue with: studio train --resume {run_dir}")
        log(f"Stopped ({e}). Continue later with: studio train --resume {run_dir}")
    except KeyboardInterrupt:
        status = "stopped"
        info.update(status="stopped", error="stopped by the user; continue with: studio train --resume " + str(run_dir))
        raise
    except Exception as e:  # recorded in run.json so the backend/UI can show it
        error = f"{type(e).__name__}: {e}"
        info.update(status="failed", error=error, traceback=traceback.format_exc())
        log(f"Run failed: {error}")
    finally:
        info["finished"] = datetime.now().isoformat(timespec="seconds")
        info["seconds"] = round(earlier + time.time() - t0, 1)
        _write_json(run_dir / "run.json", info)
        prog.update(force=True, phase={"finished": "done"}.get(status, status), eta_seconds=None)
        clear_stop(run_dir)  # handled (or too late to matter: it came during the final scoring)
        tracker.log_artifact(run_dir / "run.json")
        tracker.finish(status)

    return RunResult(run_dir, status, result, error, warnings)
