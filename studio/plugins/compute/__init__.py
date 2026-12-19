"""Compute adapters: the Python side of registry/adapters.json entries (CLAUDE.md D4).

An adapter runs a job (a `studio ...` command for one run) somewhere: this machine, a GPU box, Kaggle, the cloud.
Each registry entry names its class in `impl`; entries without one are listed but can't run jobs yet.
"""

from __future__ import annotations

import importlib

from studio.core.registry import Adapter, ComputeInstance
from studio.plugins.compute.base import ComputeAdapter, Job

__all__ = ["ComputeAdapter", "Job", "AdapterNotAvailable", "load_adapter"]


class AdapterNotAvailable(RuntimeError):
    pass


def load_adapter(entry: Adapter, instance: ComputeInstance) -> ComputeAdapter:
    if not entry.impl:
        raise AdapterNotAvailable(
            f"'{instance.name}' ({entry.name}) can't run jobs from the app yet. Use 'This machine' for now; "
            "Kaggle comes in build Step 6 and cloud later.")
    if not entry.auto:
        raise AdapterNotAvailable(f"'{instance.name}' is run by hand, so the app can't start jobs on it.")
    module_name, _, class_name = entry.impl.partition(":")
    try:
        module = importlib.import_module(module_name)
    except ImportError as e:
        raise AdapterNotAvailable(f"The '{entry.name}' adapter can't be loaded ({e}).") from e
    cls = getattr(module, class_name, None)
    if cls is None or not (isinstance(cls, type) and issubclass(cls, ComputeAdapter)):
        raise AdapterNotAvailable(f"{entry.impl} is not a ComputeAdapter class")
    return cls(entry, instance)
