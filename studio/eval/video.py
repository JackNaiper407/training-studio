"""Scoring a detector on whole videos: false alarms and missed moments, not boxes on still images.

A test video has *reference ranges*: the times when the thing to detect (e.g. smoking) really happens. Everything
outside them should be quiet. The model's alerts (smoothed time segments, see studio.inference.smoothing) are
compared with them:

- an alert that overlaps no reference range is a **false alarm**;
- a reference range that no alert overlaps is **missed**; one that an alert overlaps is **caught**.

False alarms are reported per hour of video, since that's what someone watching the alerts feels. The checked
frames (<name>-detections.jsonl) are kept, so other alert settings (minimum score, hits in the window) can be
re-scored in milliseconds without running the model again: `sweep` does that and `recommend` picks one.

No torch here: the backend and the UI's numbers use this directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from studio.inference.smoothing import EventTracker, Segment

DEFAULT_SETTINGS = {"threshold": 0.5, "min_hits": 5, "window": 10}
SWEEP_THRESHOLDS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
SWEEP_MIN_HITS = (3, 5, 7, 9)


@dataclass
class VideoScore:
    duration: float                  # seconds
    alerts: int
    false_alarms: int
    reference: int                   # reference ranges (real moments)
    caught: int
    false_alarm_seconds: float = 0.0

    @property
    def missed(self) -> int:
        return self.reference - self.caught

    def to_json(self) -> dict[str, Any]:
        return {"duration": round(self.duration, 2), "alerts": self.alerts, "false_alarms": self.false_alarms,
                "false_alarm_seconds": round(self.false_alarm_seconds, 2), "reference": self.reference,
                "caught": self.caught, "missed": self.missed}


def _overlaps(a_start: float, a_end: float, b_start: float, b_end: float) -> bool:
    return a_start < b_end and b_start < a_end


def score_video(alerts: Iterable[dict | Segment], reference: Iterable[dict], duration: float) -> VideoScore:
    """Compare one video's alerts with its reference ranges ({start, end} in seconds)."""
    al = [(a["start"], a["end"]) if isinstance(a, dict) else (a.start, a.end) for a in alerts]
    ref = [(r["start"], r["end"]) for r in reference]
    false = [(s, e) for s, e in al if not any(_overlaps(s, e, rs, re) for rs, re in ref)]
    caught = sum(1 for rs, re in ref if any(_overlaps(s, e, rs, re) for s, e in al))
    return VideoScore(duration, len(al), len(false), len(ref), caught, sum(e - s for s, e in false))


def total(scores: Iterable[VideoScore]) -> dict[str, Any]:
    """All videos together: false alarms per hour, and the share of real moments caught."""
    scores = list(scores)
    hours = sum(s.duration for s in scores) / 3600
    fa = sum(s.false_alarms for s in scores)
    ref = sum(s.reference for s in scores)
    caught = sum(s.caught for s in scores)
    return {
        "videos": len(scores),
        "hours": round(hours, 3),
        "alerts": sum(s.alerts for s in scores),
        "false_alarms": fa,
        "false_alarms_per_hour": round(fa / hours, 1) if hours else None,
        "reference": ref,
        "caught": caught,
        "missed": ref - caught,
        "caught_share": round(caught / ref, 3) if ref else None,
    }


def alerts_from_frames(frames: list[dict], alert_classes: Iterable[str], duration: float, interval: float,
                       threshold: float, min_hits: int, window: int) -> list[Segment]:
    """Re-run the alert smoothing on saved checked frames ({time, detections: [{label, score}]}) with other settings."""
    classes = set(alert_classes)
    tracker = EventTracker(window, min_hits, interval)
    for f in frames:
        hits = [d["score"] for d in f["detections"] if d["label"] in classes and d["score"] >= threshold]
        tracker.update(f["time"], bool(hits), max(hits, default=0.0))
    return tracker.finish(duration)


@dataclass
class TestVideo:
    """What scoring needs from one test video and the model's checked frames on it."""
    id: str
    duration: float
    interval: float                   # seconds between checked frames
    reference: list[dict]
    frames: list[dict]


def score_settings(videos: list[TestVideo], alert_classes: Iterable[str], threshold: float, min_hits: int,
                   window: int) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """(total, per video) for one choice of alert settings."""
    per_video = []
    for v in videos:
        segs = alerts_from_frames(v.frames, alert_classes, v.duration, v.interval, threshold, min_hits, window)
        sc = score_video(segs, v.reference, v.duration)
        per_video.append((v, sc, segs))
    rows = [{"id": v.id, **sc.to_json(), "alert_ranges": [s.to_json() for s in segs]} for v, sc, segs in per_video]
    return total(sc for _, sc, _ in per_video), rows


def sweep(videos: list[TestVideo], alert_classes: Iterable[str], lowest_threshold: float, window: int = 10,
          thresholds: Iterable[float] = SWEEP_THRESHOLDS, min_hits: Iterable[int] = SWEEP_MIN_HITS) -> list[dict]:
    """Every combination of minimum score and hits-in-window, scored on all videos. Thresholds below the one the
    frames were saved with can't be judged (those boxes were never kept), so they're skipped."""
    classes = list(alert_classes)
    out = []
    for th in thresholds:
        if th < lowest_threshold - 1e-9:
            continue
        for mh in min_hits:
            if mh > window:
                continue
            t, _ = score_settings(videos, classes, th, mh, window)
            out.append({"threshold": th, "min_hits": mh, "window": window, **t})
    return out


def recommend(rows: list[dict], current: dict[str, Any]) -> dict[str, Any] | None:
    """The settings with the fewest false alarms that still catch every real moment the current settings catch.

    Returns the chosen row with a `reason`, or None when nothing beats the current settings. When the test videos
    have no real moments at all, any strict setting looks perfect, so nothing is recommended."""
    if not rows:
        return None
    cur = next((r for r in rows if r["threshold"] == current["threshold"] and r["min_hits"] == current["min_hits"]
                and r["window"] == current["window"]), None)
    if cur is None or not cur["reference"]:
        return None
    ok = [r for r in rows if r["caught"] >= cur["caught"]]
    # Fewest false alarms; on a tie, the setting closest to the current one (smallest change).
    best = min(ok, key=lambda r: (r["false_alarms"], abs(r["threshold"] - cur["threshold"]),
                                  abs(r["min_hits"] - cur["min_hits"])))
    if best["false_alarms"] >= cur["false_alarms"]:
        return None
    return {**best, "reason": f"{cur['false_alarms'] - best['false_alarms']} fewer false alarms and still catches "
                              f"{best['caught']} of {best['reference']} real moments (now: {cur['caught']})"}
