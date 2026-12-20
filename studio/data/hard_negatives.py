"""Hard negatives: frames from false alarms, kept as training images with nothing to detect.

When someone marks a video alert as a false alarm, a few of the frames that triggered it are saved here, per
dataset, as a small COCO JSON folder (images, no boxes):

    data/hard-negatives/<dataset id>/
      train/_annotations.coco.json + images
      studio-dataset.json            name, license, and which alert each image came from

A run adds it with `extra_train` (see studio.core.config.ExtraData); the model then learns that these scenes are
*not* smoking. The frames come from the user's own videos, whose rights we can't know, so the folder's license
class is grey until the user changes it in studio-dataset.json.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

FOLDER = Path("data") / "hard-negatives"
META = "studio-dataset.json"
ANNOTATIONS = "_annotations.coco.json"
MAX_FRAMES_PER_ALERT = 12
DEFAULT_LICENSE = "Frames from your own videos (check you may use them)"


def root_for(home: Path, dataset_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", dataset_id):
        raise ValueError(f"unusable dataset id for a folder name: {dataset_id!r}")
    return home / FOLDER / dataset_id


def _read(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def _write(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)  # atomic: a crash never leaves half a file


def _load(root: Path, dataset_name: str) -> tuple[dict, dict]:
    meta = _read(root / META, None) or {"name": f"{dataset_name}: hard negatives (false alarms)",
                                        "license": DEFAULT_LICENSE, "lic": "grey", "sources": {}}
    coco = _read(root / "train" / ANNOTATIONS, None) or {"images": [], "annotations": [], "categories": []}
    return meta, coco


def info(root: Path) -> dict[str, Any] | None:
    """What's in the folder, or None if there are no frames yet."""
    meta = _read(root / META, None)
    coco = _read(root / "train" / ANNOTATIONS, None)
    if not meta or not coco or not coco.get("images"):
        return None
    return {"path": root.as_posix(), "name": meta.get("name"), "license": meta.get("license", DEFAULT_LICENSE),
            "lic": meta.get("lic", "grey"), "images": len(coco["images"]), "alerts": len(meta.get("sources", {}))}


def frame_times(frames: list[dict], start: float, end: float, alert_classes: set[str], threshold: float,
                limit: int = MAX_FRAMES_PER_ALERT) -> list[float]:
    """Times of the checked frames inside [start, end] that had an alert-class detection, spread evenly, at most
    `limit`. Falls back to evenly spaced times when no checked frame is known."""
    hits = [f["time"] for f in frames if start - 1e-3 <= f["time"] <= end + 1e-3
            and any(d["label"] in alert_classes and d["score"] >= threshold for d in f["detections"])]
    if not hits:
        n = max(1, min(limit, int((end - start) / 0.5) + 1))
        hits = [start + (end - start) * i / max(1, n - 1) for i in range(n)] if n > 1 else [start]
    if len(hits) <= limit:
        return hits
    step = (len(hits) - 1) / (limit - 1)
    return [hits[round(i * step)] for i in range(limit)]


def add_frames(root: Path, source: str, video: Path, times: list[float], dataset_name: str) -> list[str]:
    """Save the video's frames at `times` (seconds) as hard negatives, recorded under `source` (an id for the alert,
    so unmarking it can take them out again). Replaces what `source` added before. Returns the image names."""
    import cv2

    remove_source(root, source, dataset_name)
    meta, coco = _load(root, dataset_name)
    images_dir = root / "train"
    images_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"{video}: can't open the video to take frames from it")
    stem = re.sub(r"[^A-Za-z0-9_-]+", "-", video.stem)[:24].strip("-") or "video"
    next_id = max((img["id"] for img in coco["images"]), default=0) + 1
    names: list[str] = []
    try:
        for t in times:
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, t) * 1000)
            ok, frame = cap.read()
            if not ok:
                continue
            name = f"{stem}-{int(round(t * 1000)):08d}.jpg"   # short: Windows' 260-character path limit
            if any(img["file_name"] == name for img in coco["images"]):
                continue                                     # the same frame from an overlapping alert
            cv2.imwrite(str(images_dir / name), frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            h, w = frame.shape[:2]
            coco["images"].append({"id": next_id, "file_name": name, "width": w, "height": h})
            next_id += 1
            names.append(name)
    finally:
        cap.release()
    meta.setdefault("sources", {})[source] = names
    _write(images_dir / ANNOTATIONS, coco)
    _write(root / META, meta)
    return names


def remove_source(root: Path, source: str, dataset_name: str = "") -> int:
    """Take out the frames an alert added (it was unmarked, or marked correct after all). Returns how many."""
    meta, coco = _load(root, dataset_name)
    names = set(meta.get("sources", {}).pop(source, []))
    if not names:
        return 0
    keep = [img for img in coco["images"] if img["file_name"] not in names]
    for name in names:
        (root / "train" / name).unlink(missing_ok=True)
    coco["images"] = keep
    _write(root / "train" / ANNOTATIONS, coco)
    _write(root / META, meta)
    return len(names)
