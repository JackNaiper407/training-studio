"""Hugging Face Transformers plug-in (registry id "hf", Apache-2.0).

Tasks are added one module at a time; the registry already lists the tasks this plug-in is meant to cover,
and the ones without code yet are refused with a clear message.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from studio.plugins.frameworks.base import Framework, RunContext, TrainResult


class HuggingFace(Framework):
    def _task_module(self, task_id: str):
        if task_id == "detection":
            from studio.plugins.frameworks.hf import detection

            return detection
        raise NotImplementedError(
            f"The Hugging Face plug-in can't train '{task_id}' yet. Object detection works now; "
            "image classification is planned next (build plan Step 6)."
        )

    def train(self, ctx: RunContext) -> TrainResult:
        return self._task_module(ctx.run.task.id).train(ctx)

    def evaluate(self, ctx: RunContext, model_dir: Path, split: str) -> dict[str, Any]:
        return self._task_module(ctx.run.task.id).evaluate(ctx, model_dir, split)
