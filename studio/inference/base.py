"""What every predictor returns, whatever framework or file format the model comes from."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Detection:
    label: str
    score: float
    box: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels of the input image

    def to_json(self) -> dict:
        return {"label": self.label, "score": round(self.score, 4), "box": [round(v, 1) for v in self.box]}


class Detector(ABC):
    """An object detector ready to run: a trained run's model (PyTorch) or an exported ONNX bundle."""

    labels: list[str]
    source: str = ""        # what was loaded, for logs and output files

    @abstractmethod
    def detect(self, images: list[np.ndarray], threshold: float = 0.5) -> list[list[Detection]]:
        """`images` are RGB uint8 arrays (H, W, 3). Returns one list per image, highest score first."""
