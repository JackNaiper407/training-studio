"""Hugging Face Transformers plug-in (registry id "hf", Apache-2.0).

Tasks are added one module at a time; the registry already lists the tasks this plug-in is meant to cover,
and the ones without code yet are refused with a clear message.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from studio.plugins.frameworks.base import Framework, RunContext, TrainResult

READY = ("detection", "classification")


class HuggingFace(Framework):
    def _task_module(self, task_id: str):
        if task_id == "detection":
            from studio.plugins.frameworks.hf import detection

            return detection
        if task_id == "classification":
            from studio.plugins.frameworks.hf import classification

            return classification
        raise NotImplementedError(
            f"The {self.entry.name} plug-in can't train '{task_id}' yet; it can train: {', '.join(READY)}."
        )

    def train(self, ctx: RunContext) -> TrainResult:
        return self._task_module(ctx.run.task.id).train(ctx)

    def evaluate(self, ctx: RunContext, model_dir: Path, split: str) -> dict[str, Any]:
        return self._task_module(ctx.run.task.id).evaluate(ctx, model_dir, split)

    def detector(self, model_dir: Path, task: str, device: str):
        if task != "detection":
            return super().detector(model_dir, task, device)
        return self._task_module(task).HFDetector(model_dir, device)

    def classifier(self, model_dir: Path, task: str, device: str):
        if task != "classification":
            return super().classifier(model_dir, task, device)
        return self._task_module(task).HFClassifier(model_dir, device)

    def export_formats(self, task: str) -> list[str]:
        return ["onnx"] if task in READY else []

    def export(self, model_dir: Path, task: str, fmt: str, out_dir: Path, log=print) -> dict[str, Any]:
        if fmt not in self.export_formats(task):
            return super().export(model_dir, task, fmt, out_dir, log)
        return self._task_module(task).export_onnx(model_dir, out_dir, log)


class Timm(HuggingFace):
    """timm image models (registry id "timm", Apache-2.0). They load through transformers' timm wrapper
    (TimmWrapperForImageClassification), so training, evaluation and export are the classification code above."""

    def _task_module(self, task_id: str):
        if task_id != "classification":
            raise NotImplementedError(f"The {self.entry.name} plug-in trains image classification only, "
                                      f"not '{task_id}'.")
        return super()._task_module(task_id)
