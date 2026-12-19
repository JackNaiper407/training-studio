"""Rough estimates for the Train screen: time, memory, cost and the resulting license.

Time is counted in "work units": one image through a 20M-parameter detector at 640x640, forward and backward.
Seconds per unit come from earlier finished runs on the same kind of device when there are any (measured), and
otherwise from a rough default per device. Estimates say which one they used.
"""

from __future__ import annotations

import math
import statistics
from typing import Any

from studio.core.config import ResolvedRun
from studio.core.licenses import DESCRIPTION
from studio.core.registry import ComputeInstance, Registry

# Seconds per work unit on the reference hardware of each device type. Rough: the CPU value was measured on a
# 2-core laptop (the first real smoking run); the CUDA value is for the reference workstation (speed 1 in
# registry/compute.json), and other GPUs scale by their relative speed.
DEFAULT_SECONDS_PER_UNIT = {"cuda": 0.03, "mps": 0.4, "cpu": 5.0}
DEFAULT_PARAMS_M = 20.0
FROZEN_BACKBONE = 0.6     # share of the work left when the backbone is frozen (no backward pass through it)
EVAL_SHARE = 1 / 3        # an image in validation costs about a third of a training image (forward only)
STARTUP_SECONDS = 60


def work_units(train_images: int, valid_images: int, epochs: float, imgsz: int, params_m: float | None,
               freeze: bool) -> float:
    per_epoch = train_images * (FROZEN_BACKBONE if freeze else 1.0) + valid_images * EVAL_SHARE
    return epochs * per_epoch * (imgsz / 640) ** 2 * ((params_m or DEFAULT_PARAMS_M) / DEFAULT_PARAMS_M)


def subset_size(total: int, subset: int | float | None) -> int:
    if subset is None:
        return total
    if isinstance(subset, int):
        return min(subset, total)
    return max(1, round(total * subset))


def calibrate(history: list[dict[str, Any]], device: str, reg: Registry) -> list[float]:
    """Seconds per work unit measured by earlier finished runs on `device`."""
    out = []
    for info in history:
        try:
            if info.get("status") != "finished" or (info.get("device") or {}).get("type") != device:
                continue
            if info.get("resumes"):
                continue  # its train time covers only the last session, so it would look too fast
            train = info.get("train") or {}
            s = info.get("settings") or {}
            splits = (info.get("dataset") or {}).get("splits") or {}
            valid = (splits.get("valid") or splits.get("val") or {}).get("images", 0)
            model = reg.model((info.get("model") or {}).get("id") or "")
            units = work_units(train.get("train_images") or 0, valid, train.get("epochs_run") or s.get("epochs", 0),
                               int(s.get("imgsz", 640)), model.params if model else None, bool(s.get("freeze")))
            if units > 0 and train.get("seconds"):
                out.append(float(train["seconds"]) / units)
        except (TypeError, ValueError, AttributeError):
            continue
    return out


def human_time(seconds: float) -> str:
    if seconds < 90:
        return "about a minute"
    minutes = round(seconds / 60)
    if minutes < 60:
        return f"about {minutes} min"
    h, m = divmod(minutes, 60)
    if h >= 24:
        d, h = divmod(h, 24)
        return f"about {d} day{'s' if d > 1 else ''} {h} h"
    return f"about {h} h {m:02d} min"


def estimate(run: ResolvedRun, reg: Registry, counts: dict[str, int] | None, compute: ComputeInstance,
             hardware: dict[str, Any] | None, history: list[dict[str, Any]], local: bool) -> dict[str, Any]:
    """`counts`: images per split ({"train": .., "valid": .., "test": ..}), None if unknown.
    `hardware`: the compute instance's detected hardware (this machine), None for others."""
    s = run.settings
    cfg = run.config
    epochs = float(s.get("epochs", 1))
    imgsz = int(s.get("imgsz", 640))
    batch = int(s.get("batch", 8))
    freeze = bool(s.get("freeze"))
    out: dict[str, Any] = {}
    model_entry = reg.model(run.model.id) if run.model.id else None    # size and memory figures, if curated
    params = model_entry.params if model_entry else None
    vram = model_entry.vram if model_entry else None

    data_entry = reg.dataset(run.dataset.id) if run.dataset.id else None
    if counts is None and data_entry is not None and data_entry.size:
        counts = {name: round(data_entry.size * pct / 100)
                  for name, pct in zip(("train", "valid", "test"), data_entry.split)}
    if counts:
        train_images = subset_size(counts.get("train", 0), cfg.subset)
        valid_images = counts.get("valid", counts.get("val", 0))
        test_images = counts.get("test", 0) or valid_images
        out.update(train_images=train_images, epochs=epochs, steps=math.ceil(train_images / batch) * int(epochs))
    else:
        train_images = valid_images = test_images = 0

    # ---- device and speed
    if local and hardware:
        device = cfg.device if cfg.device != "auto" else hardware.get("device", "cpu")
    else:
        device = "cuda"  # remote GPU backends
    measured = calibrate(history, device, reg) if local else []
    if measured:
        per_unit = statistics.median(measured)
        basis = f"measured from {len(measured)} earlier run{'s' if len(measured) > 1 else ''} on this machine"
    else:
        per_unit = DEFAULT_SECONDS_PER_UNIT.get(device, 5.0) / (compute.speed if device == "cuda" else 1.0)
        basis = "rough default for this kind of hardware (gets measured after your first run)"
    if train_images:
        units = work_units(train_images, valid_images, epochs, imgsz, params, freeze)
        units += test_images * EVAL_SHARE * (imgsz / 640) ** 2
        seconds = STARTUP_SECONDS + units * per_unit
        out.update(seconds=round(seconds), time=human_time(seconds), basis=basis)
        out["cost_usd"] = round(seconds / 3600 * compute.cost, 2) if compute.cost else 0.0
    else:
        out.update(seconds=None, time=None, basis="dataset size unknown", cost_usd=None)
    out["device"] = device

    # ---- memory
    needed = None
    if vram:
        needed = vram * (0.35 + 0.65 * (batch / 8) * (imgsz / 640) ** 2) * (0.85 if freeze else 1.0)
        needed = round(needed, 1)
    if local and hardware:
        if device == "cpu":
            available, where = hardware.get("ram_gb"), "system memory (training on the CPU)"
        else:
            available, where = hardware.get("accelerator_memory_gb"), "GPU memory"
    else:
        available, where = compute.vram or None, "GPU memory"
    fits = None if needed is None or available is None else needed <= available
    out["memory"] = {"needed_gb": needed, "available_gb": available, "where": where, "fits": fits}

    # ---- license
    out["license"] = {"class": run.license_class, "description": DESCRIPTION[run.license_class],
                      "export_needs_confirmation": run.needs_export_confirmation}

    warnings = []
    if fits is False:
        warnings.append(f"Needs about {needed} GB of {where} but {available} GB is available: lower the batch size "
                        "or image size, or pick bigger compute.")
    if device == "cpu" and out.get("seconds") and out["seconds"] > 4 * 3600:
        warnings.append("This is long on a CPU. Try a subset or a 'fast' preset here, and do the full run on a GPU.")
    out["warnings"] = warnings
    return out
