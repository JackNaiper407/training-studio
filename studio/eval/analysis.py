"""Where a trained detector goes wrong, image by image: the Evaluate screen's confusion matrix and mistakes gallery.

`studio evaluate RUN` runs the model over a split (the held-out test split by default) and writes analysis.json:
  - confusion matrix: rows = true class (+ "background" = nothing was there), columns = predicted class
    (+ "missed" = the model found nothing); predictions below the confidence threshold don't count
  - every image's true and predicted boxes, each marked ok / wrong class / missed / false alarm,
    sorted with the worst images first

Matching is one-to-one at IoU >= 0.5: same-class pairs first (highest IoU first), then a leftover prediction
may pair with a leftover box of another class ("wrong class"). Framework-agnostic: it only needs a Detector.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np

from studio.data.coco import load_split
from studio.inference.base import Detector

BACKGROUND = "background"
MISSED = "missed"


def _iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """IoU between every box in a (N, 4) and every box in b (M, 4), boxes as x1, y1, x2, y2."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-9), 0.0)


def match_image(gt: list[tuple[str, list[float]]], preds: list[tuple[str, float, list[float]]],
                iou_threshold: float = 0.5) -> tuple[list[int | None], list[int | None]]:
    """One-to-one matches. Returns (for each true box: the index of its prediction or None,
    for each prediction: the index of its true box or None)."""
    gt_of_pred: list[int | None] = [None] * len(preds)
    pred_of_gt: list[int | None] = [None] * len(gt)
    if not gt or not preds:
        return pred_of_gt, gt_of_pred
    iou = _iou(np.array([p[2] for p in preds], dtype=float), np.array([g[1] for g in gt], dtype=float))
    for same_class in (True, False):
        pairs = [(iou[i, j], i, j) for i in range(len(preds)) for j in range(len(gt))
                 if iou[i, j] >= iou_threshold and (preds[i][0] == gt[j][0]) == same_class]
        for _, i, j in sorted(pairs, key=lambda x: -x[0]):
            if gt_of_pred[i] is None and pred_of_gt[j] is None:
                gt_of_pred[i], pred_of_gt[j] = j, i
    return pred_of_gt, gt_of_pred


def analyze(detector: Detector, data_root: str | Path, split: str = "test", conf: float = 0.5, iou: float = 0.5,
            batch: int = 4, log: Callable[[str], None] = print) -> dict[str, Any]:
    from PIL import Image

    data = load_split(data_root, split)
    labels = list(detector.labels)
    # Map the split's categories to the model's classes by name; only categories with boxes count
    # (a Roboflow export's empty parent category can share a class's name).
    used = {a["category_id"] for anns in data.annotations.values() for a in anns}
    cat_name = {c["id"]: c["name"] for c in data.categories if c["id"] in used and c["name"] in labels}
    rows, cols = labels + [BACKGROUND], labels + [MISSED]
    matrix = [[0] * len(cols) for _ in rows]
    images: list[dict[str, Any]] = []
    total = len(data.images)
    step = max(1, total // 10)

    for start in range(0, total, batch):
        infos = data.images[start:start + batch]
        rgbs = [np.array(Image.open(data.image_path(i)).convert("RGB")) for i in infos]
        for info, rgb, dets in zip(infos, rgbs, detector.detect(rgbs, conf)):
            gt = [(cat_name[a["category_id"]], [a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2],
                                                a["bbox"][1] + a["bbox"][3]])
                  for a in data.annotations.get(info["id"], []) if a["category_id"] in cat_name]
            preds = [(d.label, d.score, list(d.box)) for d in dets]
            pred_of_gt, gt_of_pred = match_image(gt, preds, iou)
            counts = {"missed": 0, "false_alarm": 0, "wrong_class": 0}
            gt_out, pred_out = [], []
            for j, (label, box) in enumerate(gt):
                i = pred_of_gt[j]
                if i is None:
                    outcome = "missed"
                    matrix[labels.index(label)][len(labels)] += 1
                else:
                    outcome = "ok" if preds[i][0] == label else "wrong_class"
                    matrix[labels.index(label)][labels.index(preds[i][0])] += 1
                if outcome != "ok":
                    counts[outcome] += 1
                gt_out.append({"label": label, "box": [round(v, 1) for v in box], "outcome": outcome})
            for i, (label, score, box) in enumerate(preds):
                j = gt_of_pred[i]
                if j is None:
                    outcome = "false_alarm"
                    counts["false_alarm"] += 1
                    matrix[len(labels)][labels.index(label)] += 1
                else:
                    outcome = "ok" if gt[j][0] == label else "wrong_class"
                pred_out.append({"label": label, "score": round(score, 4), "box": [round(v, 1) for v in box],
                                 "outcome": outcome})
            images.append({"file": info["file_name"], "width": int(rgb.shape[1]), "height": int(rgb.shape[0]),
                           "truth": gt_out, "predicted": pred_out, **counts,
                           "mistakes": sum(counts.values())})
        done = min(start + batch, total)
        if done % step < batch or done == total:
            log(f"Checked {done} of {total} images ({100 * done // max(1, total)}%)")

    images.sort(key=lambda r: (-r["mistakes"], r["file"]))
    return {
        "format_version": 1,
        "split": split,
        "conf_threshold": conf,
        "iou_threshold": iou,
        "labels": labels,
        "matrix": {"rows": rows, "cols": cols, "counts": matrix},
        "totals": {
            "images": len(images),
            "images_with_mistakes": sum(1 for r in images if r["mistakes"]),
            "boxes": sum(len(r["truth"]) for r in images),
            "missed": sum(r["missed"] for r in images),
            "false_alarm": sum(r["false_alarm"] for r in images),
            "wrong_class": sum(r["wrong_class"] for r in images),
        },
        "model": detector.source,
        "created": datetime.now().isoformat(timespec="seconds"),
        "images": images,
    }
