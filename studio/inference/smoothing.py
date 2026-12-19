"""Turning per-frame detections into time segments ("smoking from 00:12 to 00:19").

One frame can be wrong (a pen that looks like a cigarette), so a single hit isn't an event. Like the notebook, an
event needs at least `min_hits` hits among the last `window` checked frames (default 5 of 10).

Unlike the notebook, the segment's times are not delayed by the smoothing: an event starts at the first hit in the
window that triggered it, and ends at its last hit (plus one check interval, which that hit stands for). Events
whose gap is shorter than one window are merged.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field


@dataclass
class Segment:
    start: float
    end: float
    hits: int = 0
    peak_score: float = 0.0

    def to_json(self) -> dict:
        return {"start": round(self.start, 2), "end": round(self.end, 2), "duration": round(self.end - self.start, 2),
                "start_time": timecode(self.start), "end_time": timecode(self.end),
                "hits": self.hits, "peak_score": round(self.peak_score, 4)}


def timecode(seconds: float) -> str:
    """12.5 -> '00:12.50'; 3725 -> '1:02:05.00'."""
    seconds = max(0.0, seconds)
    h, rest = divmod(seconds, 3600)
    m, s = divmod(rest, 60)
    return f"{int(h)}:{int(m):02d}:{s:05.2f}" if h >= 1 else f"{int(m):02d}:{s:05.2f}"


@dataclass
class EventTracker:
    window: int = 10
    min_hits: int = 5
    interval: float = 0.2          # seconds between checked frames
    segments: list[Segment] = field(default_factory=list)

    def __post_init__(self):
        if not 1 <= self.min_hits <= self.window:
            raise ValueError(f"min_hits must be between 1 and window ({self.window}), got {self.min_hits}")
        self._recent: deque[tuple[float, bool, float]] = deque(maxlen=self.window)
        self._open: Segment | None = None
        self._last_hit = 0.0

    @property
    def active(self) -> bool:
        return self._open is not None

    def update(self, t: float, hit: bool, score: float = 0.0) -> bool:
        """Feed one checked frame at time `t`. Returns whether an event is going on now."""
        self._recent.append((t, hit, score))
        hits = sum(1 for _, h, _ in self._recent if h)
        if self._open is None and hits >= self.min_hits:
            first = next(tt for tt, h, _ in self._recent if h)
            prev = self.segments[-1] if self.segments else None
            if prev is not None and first - prev.end < self.window * self.interval:
                self._open = self.segments.pop()      # a short gap: continue the previous event
            else:
                self._open = Segment(first, first)
            for tt, h, sc in self._recent:            # the hits that led up to the trigger belong to the event
                if h and tt > self._last_hit:
                    self._add_hit(tt, sc)
        elif self._open is not None and hit:
            self._add_hit(t, score)
        if self._open is not None and hits < self.min_hits:
            self.segments.append(self._open)
            self._open = None
        return self._open is not None

    def _add_hit(self, t: float, score: float) -> None:
        seg = self._open
        seg.hits += 1
        seg.peak_score = max(seg.peak_score, score)
        seg.end = max(seg.end, t + self.interval)
        self._last_hit = t

    def finish(self, end_time: float | None = None) -> list[Segment]:
        """Close an event that is still going at the end of the video. Returns all segments."""
        if self._open is not None:
            if end_time is not None:
                self._open.end = min(self._open.end, end_time)
            self.segments.append(self._open)
            self._open = None
        return self.segments
