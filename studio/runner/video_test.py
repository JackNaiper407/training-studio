"""`studio video-test RUN`: score a detection run on the test videos (see studio.data.video_tests, studio.eval.video).

For each test video the model checks frames at a low score threshold (VIDEO_TEST_CONF) without writing an
annotated copy, and keeps the checked frames in <run>/video-test/<video id>/. Those are reused while the video is
unchanged, so running the test again (or after new test videos are added) only does the new work. The frames are
then scored with the run's current alert settings and with every setting in the sweep, and written to
<run>/video_test.json.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from studio.data import video_tests
from studio.eval.video import DEFAULT_SETTINGS, TestVideo, recommend, score_settings, sweep

VIDEO_TEST_CONF = 0.3        # keep boxes down to this score, so stricter settings can be tried afterwards
CHECKS_PER_SECOND = 5.0
RESULT_FILE = "video_test.json"


def _read(path: Path) -> Any:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def default_tests_root(run_dir: Path) -> Path:
    info = _read(run_dir / "run.json") or {}
    ds = (info.get("dataset") or {}).get("id")
    if not ds:
        raise ValueError(f"{run_dir}: run.json doesn't name a registry dataset; pass --tests")
    return video_tests.FOLDER / ds


def load_frames(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return sorted((json.loads(line) for line in f if line.strip()), key=lambda r: r["time"])


def run_video_test(run_dir: Path, tests_root: Path | None = None, device: str = "auto", progress: bool = True,
                   log: Callable[[str], None] = print, load=None) -> dict[str, Any]:
    """Score `run_dir` on the test videos and write <run>/video_test.json. `load` (tests) replaces load_model."""
    from studio.inference.media import predict_video
    from studio.inference.models import load_model

    tests_root = tests_root or default_tests_root(run_dir)
    tests = video_tests.load(tests_root)
    if not tests:
        raise ValueError(f"no test videos in {tests_root}. Add some on the Try it screen: check every alert of a "
                         f"video, then 'Use as a test video'.")
    model = None
    videos: list[TestVideo] = []
    alert_classes: list[str] | None = None
    work = run_dir / "video-test"
    for i, t in enumerate(tests, 1):
        video = tests_root / t["video"]
        if not video.is_file():
            raise FileNotFoundError(f"test video '{t['id']}': file missing ({video})")
        out = work / t["id"]
        stamp = {"video_size": video.stat().st_size, "video_mtime": int(video.stat().st_mtime),
                 "conf": VIDEO_TEST_CONF, "rate": CHECKS_PER_SECOND}
        summary = _read(out / "segments.json") if _read(out / "stamp.json") == stamp else None
        if summary is None:
            if model is None:
                model = (load or load_model)(run_dir, device)
                if model.task != "detection":
                    raise NotImplementedError(f"the video test is for detection runs, not '{model.task}'")
            log(f"[{i}/{len(tests)}] {t['name']}: checking frames ({t['duration'] / 60:.1f} min of video)")
            out.mkdir(parents=True, exist_ok=True)
            alert = set(model.alert_classes) if model.alert_classes else None
            summary = predict_video(model.predictor, video, out, VIDEO_TEST_CONF, CHECKS_PER_SECOND,
                                    alert=alert, progress=progress, log=log, annotate=False)
            (out / "segments.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
            (out / "stamp.json").write_text(json.dumps(stamp) + "\n", encoding="utf-8")
        else:
            log(f"[{i}/{len(tests)}] {t['name']}: using the frames checked earlier")
        alert_classes = summary["alert_classes"]
        interval = summary["settings"]["check_every_frames"] / summary["video"]["fps"]
        frames = load_frames(out / summary["files"]["detections"])
        videos.append(TestVideo(t["id"], summary["video"]["duration"], interval, t["reference"], frames))

    info = _read(run_dir / "run.json") or {}
    current = {**DEFAULT_SETTINGS, **(info.get("alert_settings") or {})}
    cur_total, per_video = score_settings(videos, alert_classes or [], current["threshold"], current["min_hits"],
                                          current["window"])
    names = {t["id"]: t["name"] for t in tests}
    for row in per_video:
        row["name"] = names.get(row["id"], row["id"])
        row["reference_ranges"] = next(t["reference"] for t in tests if t["id"] == row["id"])
    rows = sweep(videos, alert_classes or [], VIDEO_TEST_CONF, current["window"])
    result = {
        "created": datetime.now().isoformat(timespec="seconds"),
        "tests": str(tests_root),
        "alert_classes": alert_classes,
        "saved_threshold": VIDEO_TEST_CONF,
        "current": {"settings": current, "total": cur_total, "videos": per_video},
        "sweep": rows,
        "recommended": recommend(rows, current),
    }
    (run_dir / RESULT_FILE).write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    return result


def rescore(result: dict[str, Any], run_dir: Path, settings: dict[str, Any]) -> dict[str, Any]:
    """The saved video test scored again with other alert settings, from the frames already checked (no model)."""
    videos = []
    for row in result["current"]["videos"]:
        out = run_dir / "video-test" / row["id"]
        summary = _read(out / "segments.json")
        if summary is None:
            return result  # the checked frames are gone; the next video test run rebuilds them
        interval = summary["settings"]["check_every_frames"] / summary["video"]["fps"]
        videos.append(TestVideo(row["id"], summary["video"]["duration"], interval, row["reference_ranges"],
                                load_frames(out / summary["files"]["detections"])))
    current = {**DEFAULT_SETTINGS, **settings}
    cur_total, per_video = score_settings(videos, result.get("alert_classes") or [], current["threshold"],
                                          current["min_hits"], current["window"])
    for row, old in zip(per_video, result["current"]["videos"]):
        row["name"], row["reference_ranges"] = old.get("name", row["id"]), old["reference_ranges"]
    rows = result["sweep"] if all(r["window"] == current["window"] for r in result["sweep"]) else \
        sweep(videos, result.get("alert_classes") or [], result.get("saved_threshold", VIDEO_TEST_CONF),
              current["window"])
    return {**result, "current": {"settings": current, "total": cur_total, "videos": per_video}, "sweep": rows,
            "recommended": recommend(rows, current)}
