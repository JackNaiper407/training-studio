"""Running a detector on images and videos, drawing the boxes, and finding time segments in video."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from studio.inference.base import Classifier, Detection, Detector
from studio.inference.smoothing import EventTracker, timecode

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".webm", ".mpg", ".mpeg", ".wmv"}

ALERT_COLOR = (0, 0, 255)       # BGR: red
OTHER_COLOR = (60, 180, 60)     # green


def _cv2():
    import cv2

    return cv2


def draw(frame: np.ndarray, dets: list[Detection], alert: set[str] | None, banner: str | None = None) -> None:
    """Draw boxes (alert classes in red, others in green) and an optional banner on a BGR frame, in place."""
    cv2 = _cv2()
    h, w = frame.shape[:2]
    scale = max(0.45, min(w, h) / 900)
    thick = max(1, round(min(w, h) / 400))
    if banner:  # first, so box labels stay readable on top of it
        bscale = scale * 1.6
        (tw, th), base = cv2.getTextSize(banner, cv2.FONT_HERSHEY_SIMPLEX, bscale, thick + 1)
        cv2.rectangle(frame, (0, 0), (tw + 24, th + base + 20), ALERT_COLOR, -1)
        cv2.putText(frame, banner, (12, th + 10), cv2.FONT_HERSHEY_SIMPLEX, bscale, (255, 255, 255), thick + 1,
                    cv2.LINE_AA)
    for d in dets:
        color = ALERT_COLOR if alert is None or d.label in alert else OTHER_COLOR
        x1, y1, x2, y2 = (int(round(v)) for v in d.box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thick)
        text = f"{d.label} {d.score:.2f}"
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)
        ty = max(y1, th + base + 2)
        cv2.rectangle(frame, (x1, ty - th - base - 2), (x1 + tw + 4, ty), color, -1)
        cv2.putText(frame, text, (x1 + 2, ty - base), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), thick,
                    cv2.LINE_AA)


def list_images(folder: Path, recursive: bool = False) -> list[Path]:
    """Images in `folder`; with `recursive`, also in its sub-folders (e.g. a folder-per-class split)."""
    found = folder.rglob("*") if recursive else folder.iterdir()
    return sorted(p for p in found if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def predict_images(detector: Detector, paths: list[Path], out_dir: Path, threshold: float = 0.5,
                   alert: set[str] | None = None, batch: int = 4) -> dict[str, Any]:
    """Annotated copies of the images plus detections.json."""
    from PIL import Image

    cv2 = _cv2()
    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for i in range(0, len(paths), batch):
        chunk = paths[i:i + batch]
        rgbs = [np.array(Image.open(p).convert("RGB")) for p in chunk]
        for p, rgb, dets in zip(chunk, rgbs, detector.detect(rgbs, threshold)):
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            draw(bgr, dets, alert)
            out = out_dir / (p.stem + (p.suffix if p.suffix.lower() in {".jpg", ".jpeg", ".png"} else ".png"))
            cv2.imwrite(str(out), bgr)
            results.append({"file": str(p), "annotated": out.name, "width": rgb.shape[1], "height": rgb.shape[0],
                            "alert": any(alert is None or d.label in alert for d in dets),
                            "detections": [d.to_json() for d in dets]})
    summary = {"model": detector.source, "threshold": threshold,
               "alert_classes": sorted(alert) if alert is not None else None, "images": results}
    (out_dir / "detections.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def classify_images(classifier: Classifier, paths: list[Path], out_dir: Path, alert: list[str] | None = None,
                    batch: int = 8, top_k: int = 5) -> dict[str, Any]:
    """Each image's best guesses, written to classifications.json (no annotated copies: the answer is one label)."""
    from PIL import Image

    out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for i in range(0, len(paths), batch):
        chunk = paths[i:i + batch]
        rgbs = [np.array(Image.open(p).convert("RGB")) for p in chunk]
        for p, rgb, guesses in zip(chunk, rgbs, classifier.classify(rgbs, top_k)):
            results.append({"file": str(p), "width": rgb.shape[1], "height": rgb.shape[0],
                            "label": guesses[0].label, "score": round(guesses[0].score, 4),
                            "alert": bool(alert) and guesses[0].label in alert,
                            "top": [g.to_json() for g in guesses]})
    summary = {"model": classifier.source, "alert_classes": sorted(alert) if alert else None, "images": results}
    (out_dir / "classifications.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def predict_video(detector: Detector, path: Path, out_dir: Path, threshold: float = 0.5,
                  checks_per_second: float = 5.0, window: int = 10, min_hits: int = 5,
                  alert: set[str] | None = None, progress: bool = True,
                  log: Callable[[str], None] = print, annotate: bool = True) -> dict[str, Any]:
    """Check about `checks_per_second` frames per second, smooth the hits into segments, and write:
    <name>-annotated.mp4 (unless annotate=False: the video test only needs the numbers), <name>-segments.json and
    <name>-detections.jsonl (every checked frame)."""
    cv2 = _cv2()
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"{path}: can't open this video (unsupported format or damaged file)")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps > 1000:  # 0, NaN or nonsense from some containers
        fps = 25.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or None
    every = max(1, round(fps / checks_per_second))
    interval = every / fps

    out_dir.mkdir(parents=True, exist_ok=True)
    video_out = out_dir / f"{path.stem}-annotated.mp4"
    writer = None
    if annotate:
        writer = cv2.VideoWriter(str(video_out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError(f"can't write {video_out} (OpenCV has no mp4 encoder here)")

    labels = list(detector.labels)
    alert_set = set(labels) if alert is None else set(alert)
    per_class = {c: EventTracker(window, min_hits, interval) for c in labels}
    alerts = EventTracker(window, min_hits, interval)
    bar = None
    if progress:
        from tqdm import tqdm

        bar = tqdm(total=total, unit="frame", desc=path.name)

    step = max(1, (total or 0) // 20)  # without a progress bar: a log line every 5%
    dets: list[Detection] = []
    banner_classes: list[str] = []
    idx = checked = 0
    with (out_dir / f"{path.stem}-detections.jsonl").open("w", encoding="utf-8") as frames_log:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = idx / fps
            if idx % every == 0:
                dets = detector.detect([cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)], threshold)[0]
                checked += 1
                for c, tracker in per_class.items():
                    scores = [d.score for d in dets if d.label == c]
                    tracker.update(t, bool(scores), max(scores, default=0.0))
                hits = [d for d in dets if d.label in alert_set]
                hit_labels: dict[str, float] = {}
                for d in hits:
                    hit_labels[d.label] = max(hit_labels.get(d.label, 0.0), d.score)
                alerts.update(t, bool(hits), max((d.score for d in hits), default=0.0), hit_labels)
                if hits:
                    banner_classes = sorted({d.label for d in hits})
                frames_log.write(json.dumps({"frame": idx, "time": round(t, 3),
                                             "detections": [d.to_json() for d in dets]}) + "\n")
            if writer is not None:
                banner = ("DETECTED: " + ", ".join(banner_classes)) if alerts.active and banner_classes else None
                draw(frame, dets, alert_set, banner)
                writer.write(frame)
            idx += 1
            if bar is not None:
                bar.update(1)
            elif total and (idx % step == 0 or idx == total):
                log(f"Checked {idx} of {total} frames ({100 * idx // total}%)")
    cap.release()
    if writer is not None:
        writer.release()
    if bar is not None:
        bar.close()

    duration = idx / fps
    result = {
        "input": str(path),
        "model": detector.source,
        "video": {"fps": round(fps, 3), "frames": idx, "duration": round(duration, 2),
                  "duration_time": timecode(duration), "width": w, "height": h},
        "settings": {"threshold": threshold, "checks_per_second": checks_per_second, "check_every_frames": every,
                     "frames_checked": checked, "window": window, "min_hits": min_hits},
        "alert_classes": sorted(alert_set),
        "alerts": [s.to_json() for s in alerts.finish(duration)],
        "per_class": {c: [s.to_json() for s in tr.finish(duration)] for c, tr in per_class.items()},
        "files": {"video": video_out.name if annotate else None, "detections": f"{path.stem}-detections.jsonl"},
    }
    (out_dir / f"{path.stem}-segments.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result
