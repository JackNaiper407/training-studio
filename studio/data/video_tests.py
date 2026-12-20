"""Test videos: real footage with the times the thing to detect really happens, for the video test.

One set per dataset (its classes are the dataset's):

    data/video-tests/<dataset id>/
      tests.json      [{id, name, video, duration, reference: [{start, end}], added, source}]
      videos/         the videos (a hard link to the uploaded file where the disk allows, else a copy)

A test video is made on the Try it screen once every alert of a prediction has been checked: the reference ranges
are the alerts marked correct plus the moments marked as missed. Everything else in the video counts as quiet, so
an alert there is a false alarm.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

FOLDER = Path("data") / "video-tests"
TESTS = "tests.json"


def root_for(home: Path, dataset_id: str) -> Path:
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", dataset_id):
        raise ValueError(f"unusable dataset id for a folder name: {dataset_id!r}")
    return home / FOLDER / dataset_id


def load(root: Path) -> list[dict[str, Any]]:
    try:
        data = json.loads((root / TESTS).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return []
    return data if isinstance(data, list) else []


def _save(root: Path, tests: list[dict[str, Any]]) -> None:
    root.mkdir(parents=True, exist_ok=True)
    tmp = root / (TESTS + ".tmp")
    tmp.write_text(json.dumps(tests, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, root / TESTS)


def clean_ranges(ranges: list[dict[str, Any]], duration: float | None = None) -> list[dict[str, float]]:
    """Sorted, merged where they overlap, clipped to the video; raises ValueError for nonsense."""
    out: list[list[float]] = []
    for r in ranges:
        s, e = float(r["start"]), float(r["end"])
        if s < 0 or e <= s:
            raise ValueError(f"a range must end after it starts: {s:.2f}–{e:.2f}")
        if duration is not None:
            s, e = min(s, duration), min(e, duration)
            if e <= s:
                raise ValueError(f"the range {s:.2f}–{e:.2f} is past the end of the video ({duration:.2f} s)")
        out.append([s, e])
    out.sort()
    merged: list[list[float]] = []
    for s, e in out:
        if merged and s <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], e)
        else:
            merged.append([s, e])
    return [{"start": round(s, 2), "end": round(e, 2)} for s, e in merged]


def add_or_update(root: Path, *, source: str, name: str, video: Path, duration: float,
                  reference: list[dict[str, Any]]) -> dict[str, Any]:
    """Save (or update, by `source`) a test video. The video file is linked or copied into the set once."""
    tests = load(root)
    existing = next((t for t in tests if t.get("source") == source), None)
    reference = clean_ranges(reference, duration)
    if existing is not None:
        existing.update(reference=reference, name=name, updated=datetime.now().isoformat(timespec="seconds"))
        _save(root, tests)
        return existing
    stem = re.sub(r"[^A-Za-z0-9_-]+", "-", video.stem)[:24].strip("-") or "video"
    test_id, n = stem, 1
    while any(t["id"] == test_id for t in tests):
        n += 1
        test_id = f"{stem}-{n}"
    target = root / "videos" / f"{test_id}{video.suffix.lower()}"
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        try:
            os.link(video, target)           # no second copy of a big file when it's on the same disk
        except OSError:
            shutil.copy2(video, target)
    entry = {"id": test_id, "name": name, "video": target.relative_to(root).as_posix(), "duration": round(duration, 2),
             "reference": reference, "source": source, "added": datetime.now().isoformat(timespec="seconds")}
    tests.append(entry)
    _save(root, tests)
    return entry


def remove(root: Path, test_id: str) -> bool:
    tests = load(root)
    entry = next((t for t in tests if t["id"] == test_id), None)
    if entry is None:
        return False
    tests.remove(entry)
    _save(root, tests)
    (root / entry["video"]).unlink(missing_ok=True)
    return True
