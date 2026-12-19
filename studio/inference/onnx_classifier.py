"""Running an exported ONNX classification bundle with ONNX Runtime: no PyTorch or transformers needed.

model.onnx takes `pixel_values` (N, 3, H, W) float32 and returns `logits` (N, C); softmax gives the class scores.
Preprocessing is shared with the detection bundle (resize, scale, normalize), so the same studio-onnx.json fields
describe it. Plain numpy + Pillow + onnxruntime, like onnx_detector.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from studio.inference.base import Classifier, Guess
from studio.inference.onnx_detector import META_FILE, preprocess

POSTPROCESS = "softmax over logits"


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits.astype(np.float64) - logits.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


class OnnxClassifier(Classifier):
    def __init__(self, bundle: str | Path, providers: list[str] | None = None):
        import onnxruntime as ort

        bundle = Path(bundle)
        self.meta = json.loads((bundle / META_FILE).read_text(encoding="utf-8"))
        if self.meta.get("postprocess") != POSTPROCESS:
            raise ValueError(f"{bundle}: unknown post-processing '{self.meta.get('postprocess')}'")
        self.labels = list(self.meta["labels"])
        available = ort.get_available_providers()
        chosen = [p for p in (providers or ["CUDAExecutionProvider", "CPUExecutionProvider"]) if p in available]
        self.session = ort.InferenceSession(str(bundle / "model.onnx"), providers=chosen or None)
        self.source = f"ONNX bundle {bundle} ({self.session.get_providers()[0]})"

    def classify(self, images: list[np.ndarray], top_k: int = 5) -> list[list[Guess]]:
        if not images:
            return []
        (logits,) = self.session.run(["logits"], {"pixel_values": preprocess(images, self.meta)})
        out = []
        for p in softmax(logits):
            order = np.argsort(-p)[:top_k]
            out.append([Guess(self.labels[i], float(p[i])) for i in order])
        return out
