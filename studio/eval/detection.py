"""Detection scoring shared by every detection plug-in, so all of them report the same numbers.

Metric names match registry/tasks.json for "detection": mAP50, mAP50-95, Precision, Recall.
- mAP50 / mAP50-95: torchmetrics MeanAveragePrecision over all predictions (threshold-free).
- Precision / Recall: at one confidence threshold (default 0.5) and IoU 0.5, i.e. what you'd see in practice.
Boxes are [x1, y1, x2, y2] in pixels.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any

import torch

MAX_DETECTIONS = 100


def match_counts(
    pred_boxes: torch.Tensor, pred_labels: torch.Tensor, gt_boxes: torch.Tensor, gt_labels: torch.Tensor,
    iou_threshold: float = 0.5,
) -> dict[int, list[int]]:
    """Greedy one-to-one matching of predictions to ground truth of the same class, highest IoU first.

    Predictions must already be filtered by confidence. Returns {class: [tp, fp, fn]}.
    """
    from torchvision.ops import box_iou

    counts: dict[int, list[int]] = defaultdict(lambda: [0, 0, 0])
    classes = set(pred_labels.tolist()) | set(gt_labels.tolist())
    for c in classes:
        p = pred_boxes[pred_labels == c]
        g = gt_boxes[gt_labels == c]
        tp = 0
        if len(p) and len(g):
            iou = box_iou(p, g)
            pairs = (iou >= iou_threshold).nonzero().tolist()
            pairs.sort(key=lambda ij: -iou[ij[0], ij[1]].item())
            used_p, used_g = set(), set()
            for i, j in pairs:
                if i not in used_p and j not in used_g:
                    used_p.add(i)
                    used_g.add(j)
                    tp += 1
        counts[c][0] += tp
        counts[c][1] += len(p) - tp
        counts[c][2] += len(g) - tp
    return counts


def _ratio(a: int, b: int) -> float | None:
    return a / b if b else None


class DetectionScorer:
    def __init__(self, labels: list[str], conf_threshold: float = 0.5, iou_threshold: float = 0.5):
        from torchmetrics.detection import MeanAveragePrecision

        self.labels = labels
        self.conf = conf_threshold
        self.iou = iou_threshold
        self.map = MeanAveragePrecision(box_format="xyxy", class_metrics=True)
        self.counts: dict[int, list[int]] = defaultdict(lambda: [0, 0, 0])
        self.gt_per_class: dict[int, int] = defaultdict(int)
        self.images = 0

    def update(self, pred: dict[str, torch.Tensor], gt_boxes: torch.Tensor, gt_labels: torch.Tensor) -> None:
        """`pred` has boxes, scores, labels (low threshold, e.g. 0.01, so mAP sees the full ranking)."""
        pred = {k: pred[k].detach().float().cpu() if k != "labels" else pred[k].detach().long().cpu()
                for k in ("boxes", "scores", "labels")}
        gt_boxes = gt_boxes.float().reshape(-1, 4).cpu()
        gt_labels = gt_labels.long().cpu()
        # COCO mAP counts at most 100 detections per image; keep the 100 most confident (DETR-style models emit 300).
        top = pred["scores"].argsort(descending=True)[:MAX_DETECTIONS]
        pred = {k: v[top] for k, v in pred.items()}
        self.map.update([pred], [{"boxes": gt_boxes, "labels": gt_labels}])
        keep = pred["scores"] >= self.conf
        for c, (tp, fp, fn) in match_counts(pred["boxes"][keep], pred["labels"][keep], gt_boxes, gt_labels, self.iou).items():
            self.counts[c][0] += tp
            self.counts[c][1] += fp
            self.counts[c][2] += fn
        for c in gt_labels.tolist():
            self.gt_per_class[c] += 1
        self.images += 1

    def compute(self) -> dict[str, Any]:
        r = self.map.compute()
        tp = sum(c[0] for c in self.counts.values())
        fp = sum(c[1] for c in self.counts.values())
        fn = sum(c[2] for c in self.counts.values())

        per_class_map: dict[int, float] = {}
        classes = r["classes"].reshape(-1).tolist()
        values = r["map_per_class"].reshape(-1).tolist()
        for c, v in zip(classes, values):
            per_class_map[int(c)] = v

        per_class = {}
        for i, name in enumerate(self.labels):
            t, f, n = self.counts.get(i, [0, 0, 0])
            m = per_class_map.get(i)
            per_class[name] = {
                "mAP50-95": None if m is None or m < 0 else round(m, 4),
                "Precision": _round(_ratio(t, t + f)),
                "Recall": _round(_ratio(t, t + n)),
                "boxes": self.gt_per_class.get(i, 0),
            }
        return {
            "metrics": {
                "mAP50": _round(_valid(r["map_50"].item())),
                "mAP50-95": _round(_valid(r["map"].item())),
                "Precision": _round(_ratio(tp, tp + fp)),
                "Recall": _round(_ratio(tp, tp + fn)),
            },
            "per_class": per_class,
            "images": self.images,
            "boxes": sum(self.gt_per_class.values()),
            "conf_threshold": self.conf,
            "iou_threshold": self.iou,
        }


def _valid(v: float) -> float | None:
    return None if v < 0 else v  # torchmetrics uses -1 for "no ground truth"


def _round(v: float | None) -> float | None:
    return None if v is None else round(v, 4)
