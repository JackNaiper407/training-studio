"""Running an exported ONNX detection bundle with ONNX Runtime: no PyTorch or transformers needed.

A bundle is a folder made by `studio export --format onnx`:

    model.onnx          input `pixel_values` (N, 3, H, W) float32 -> `logits` (N, Q, C), `pred_boxes` (N, Q, 4)
    studio-onnx.json    labels, input size, preprocessing and post-processing settings, license
    LICENSE-NOTE.txt    the licenses the model carries
    README.txt          how to use it

Pre- and post-processing here are plain numpy + Pillow, so this file (with base.py) can be copied into a product
that only has numpy, Pillow and onnxruntime.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from studio.inference.base import Detection, Detector

META_FILE = "studio-onnx.json"
POSTPROCESS = "detr-sigmoid-topk"  # RT-DETR / D-FINE: sigmoid scores, top-k over all (query, class) pairs


def preprocess(images: list[np.ndarray], meta: dict) -> np.ndarray:
    """RGB uint8 (H, W, 3) images -> float32 (N, 3, H', W'), as the model's image processor does it."""
    h, w = meta["image_size"]
    out = np.empty((len(images), 3, h, w), dtype=np.float32)
    mean = np.asarray(meta["normalize"]["mean"], dtype=np.float32).reshape(3, 1, 1) if meta.get("normalize") else None
    std = np.asarray(meta["normalize"]["std"], dtype=np.float32).reshape(3, 1, 1) if meta.get("normalize") else None
    for i, img in enumerate(images):
        resized = Image.fromarray(img).resize((w, h), Image.Resampling.BILINEAR)
        x = np.asarray(resized, dtype=np.float32).transpose(2, 0, 1) * float(meta.get("rescale_factor", 1 / 255))
        if mean is not None:
            x = (x - mean) / std
        out[i] = x
    return out


def postprocess(logits: np.ndarray, boxes: np.ndarray, sizes: list[tuple[int, int]], labels: list[str],
                threshold: float, top_k: int) -> list[list[Detection]]:
    """Model outputs -> detections in pixels. `boxes` are (cx, cy, w, h) relative to the image; `sizes` are (H, W)."""
    results = []
    n_classes = logits.shape[-1]
    for lg, bx, (h, w) in zip(logits, boxes, sizes):
        scores = 1.0 / (1.0 + np.exp(-lg.astype(np.float64)))         # (Q, C)
        flat = scores.reshape(-1)
        k = min(top_k, flat.size)
        idx = np.argpartition(-flat, k - 1)[:k]
        idx = idx[np.argsort(-flat[idx], kind="stable")]
        dets = []
        for j in idx:
            s = float(flat[j])
            if s <= threshold:
                break
            q, c = divmod(int(j), n_classes)
            cx, cy, bw, bh = bx[q]
            dets.append(Detection(labels[c], s, (float((cx - bw / 2) * w), float((cy - bh / 2) * h),
                                                 float((cx + bw / 2) * w), float((cy + bh / 2) * h))))
        results.append(dets)
    return results


class OnnxDetector(Detector):
    def __init__(self, bundle: str | Path, providers: list[str] | None = None):
        import onnxruntime as ort

        bundle = Path(bundle)
        self.meta = json.loads((bundle / META_FILE).read_text(encoding="utf-8"))
        if self.meta.get("postprocess") != POSTPROCESS:
            raise ValueError(f"{bundle}: unknown post-processing '{self.meta.get('postprocess')}'")
        self.labels = list(self.meta["labels"])
        available = ort.get_available_providers()
        # CUDA when onnxruntime-gpu is installed, otherwise CPU. (CoreML on Macs isn't used yet: it doesn't run
        # every operator these models need.)
        chosen = [p for p in (providers or ["CUDAExecutionProvider", "CPUExecutionProvider"]) if p in available]
        self.session = ort.InferenceSession(str(bundle / "model.onnx"), providers=chosen or None)
        self.source = f"ONNX bundle {bundle} ({self.session.get_providers()[0]})"

    def detect(self, images: list[np.ndarray], threshold: float = 0.5) -> list[list[Detection]]:
        if not images:
            return []
        x = preprocess(images, self.meta)
        logits, boxes = self.session.run(["logits", "pred_boxes"], {"pixel_values": x})
        sizes = [(img.shape[0], img.shape[1]) for img in images]
        return postprocess(logits, boxes, sizes, self.labels, threshold, int(self.meta.get("top_k", 300)))
