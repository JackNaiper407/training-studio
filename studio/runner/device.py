"""Pick the compute device automatically: cuda -> mps -> cpu (see CLAUDE.md, Portability)."""

from __future__ import annotations

import os
import platform
from dataclasses import dataclass

VALID = ("auto", "cuda", "mps", "cpu")


@dataclass(frozen=True)
class DeviceInfo:
    device: str          # "cuda", "mps" or "cpu"
    name: str            # human-readable hardware name
    memory_gb: float | None  # GPU memory if known (None for CPU / unified memory)


def _mps_available(torch) -> bool:
    mps = getattr(torch.backends, "mps", None)
    return bool(mps and mps.is_available())


def resolve_device(requested: str = "auto") -> str:
    """Return the device to use. `requested` comes from the run config (`device:`)."""
    import torch

    requested = (requested or "auto").lower()
    if requested not in VALID:
        raise ValueError(f"device must be one of {VALID}, got {requested!r}")

    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("device: cuda was requested, but no CUDA GPU is available on this machine")
    if requested == "mps" and not _mps_available(torch):
        raise RuntimeError("device: mps was requested, but the Apple GPU (MPS) is not available on this machine")
    if requested != "auto":
        return requested

    if torch.cuda.is_available():
        return "cuda"
    if _mps_available(torch):
        # Some ops aren't implemented on MPS yet; let them fall back to CPU instead of failing.
        os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
        return "mps"
    return "cpu"


def describe(device: str) -> DeviceInfo:
    import torch

    if device == "cuda":
        props = torch.cuda.get_device_properties(0)
        return DeviceInfo("cuda", props.name, round(props.total_memory / 1024**3, 1))
    if device == "mps":
        return DeviceInfo("mps", f"Apple GPU ({platform.machine()})", None)
    cpu = platform.processor() or platform.machine() or "CPU"
    return DeviceInfo("cpu", cpu, None)
