"""Framework plug-ins: the Python side of registry/plugins.json entries (CLAUDE.md D1/D2).

Each registry entry names its class in `impl` ("package.module:ClassName"), so adding a framework
means a registry entry plus a class, never an edit to a hard-coded list.
"""

from __future__ import annotations

import importlib

from studio.core.registry import FrameworkPlugin
from studio.plugins.frameworks.base import Framework, RunContext, StopRequested, TrainResult

__all__ = ["Framework", "RunContext", "StopRequested", "TrainResult", "load_framework", "PluginNotAvailable"]


class PluginNotAvailable(RuntimeError):
    pass


def load_framework(entry: FrameworkPlugin) -> Framework:
    if not entry.impl:
        raise PluginNotAvailable(
            f"The '{entry.name}' plug-in is in the registry but can't train yet (no implementation). "
            "Pick a model that uses an implemented plug-in, such as 'hf'."
        )
    module_name, _, class_name = entry.impl.partition(":")
    try:
        module = importlib.import_module(module_name)
    except ImportError as e:
        raise PluginNotAvailable(f"The '{entry.name}' plug-in can't be loaded ({e}). Is its optional extra installed?") from e
    cls = getattr(module, class_name, None)
    if cls is None or not (isinstance(cls, type) and issubclass(cls, Framework)):
        raise PluginNotAvailable(f"{entry.impl} is not a Framework class")
    return cls(entry)
