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
    return DeviceInfo("cpu", cpu_name(), None)


# --------------------------------------------------------------------------- whole-machine description
def cpu_name() -> str:
    """The CPU's marketing name, e.g. "Intel(R) Core(TM) i5-7200U CPU @ 2.50GHz" or "Apple M5"."""
    system = platform.system()
    try:
        if system == "Windows":
            import winreg

            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                return str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
        if system == "Darwin":
            import subprocess

            out = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                                 timeout=5)
            if out.stdout.strip():
                return out.stdout.strip()
        if system == "Linux":
            for line in open("/proc/cpuinfo", encoding="utf-8"):
                if line.lower().startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except (OSError, ValueError, ImportError):
        pass
    return platform.processor() or platform.machine() or "CPU"


def ram_gb() -> float | None:
    """Total system memory in GB, or None if it can't be read. No extra packages needed."""
    system = platform.system()
    try:
        if system == "Windows":
            import ctypes

            class MemoryStatus(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

            m = MemoryStatus()
            m.dwLength = ctypes.sizeof(MemoryStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
                return round(m.ullTotalPhys / 1024**3, 1)
        elif system == "Darwin":
            import subprocess

            out = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True, timeout=5)
            return round(int(out.stdout.strip()) / 1024**3, 1)
        elif system == "Linux":
            for line in open("/proc/meminfo", encoding="utf-8"):
                if line.startswith("MemTotal:"):
                    return round(int(line.split()[1]) / 1024**2, 1)
    except (OSError, ValueError, AttributeError, ImportError):
        pass
    return None


def system_info() -> dict:
    """What this machine offers for training: shown on the Compute screen and used for estimates."""
    import torch

    device = resolve_device("auto")
    d = describe(device)
    cpu = cpu_name()
    ram = ram_gb()
    if device == "cuda":
        accel, mem, note = d.name, d.memory_gb, f"NVIDIA GPU, {d.memory_gb} GB"
    elif device == "mps":
        # Apple GPUs share the system memory.
        accel, mem, note = f"{cpu} GPU", ram, f"Apple GPU, shares {ram} GB with the system" if ram else "Apple GPU"
    else:
        accel, mem, note = None, None, "No GPU that PyTorch can use: training runs on the CPU (slow; fine for small jobs)"
    return {
        "device": device,
        "accelerator": accel,
        "accelerator_memory_gb": mem,
        "cpu": cpu,
        "cpu_cores": os.cpu_count(),
        "ram_gb": ram,
        "os": f"{platform.system()} {platform.release()}",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "note": note,
    }
