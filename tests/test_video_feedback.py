"""Checking video alerts (false alarm / correct), hard negatives, test videos and the video test.

studio/eval/video.py, studio/data/hard_negatives.py, studio/data/video_tests.py, studio/runner/video_test.py and
the routes in studio/backend/feedback.py. Videos are tiny synthetic clips; the detector is scripted (no model)."""

import json
from pathlib import Path

import numpy as np
import pytest

from studio.core.config import ConfigError, parse_run_config, resolve_run
from studio.core.registry import load_registry
from studio.data import hard_negatives, video_tests
from studio.data.coco import load_split, merge_extra
from studio.eval.video import TestVideo, alerts_from_frames, recommend, score_settings, score_video, sweep, total
from studio.inference.base import Detection, Detector
from tests.test_backend import api, fake, write_run  # noqa: F401  (api is a fixture)
from tests.test_backend_media import _dataset_in_home


def make_video(path: Path, seconds: float = 4.0, fps: int = 10, size=(64, 48)) -> Path:
    import cv2

    path.parent.mkdir(parents=True, exist_ok=True)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(int(seconds * fps)):
        frame = np.full((size[1], size[0], 3), (i * 6) % 255, dtype=np.uint8)
        w.write(frame)
    w.release()
    return path


def frames_with_hits(hit_times: set[float], duration=10.0, step=0.2, score=0.8, label="smoking"):
    out, t = [], 0.0
    while t < duration - 1e-9:
        t_r = round(t, 2)
        dets = [{"label": label, "score": score, "box": [0, 0, 10, 10]}] if t_r in hit_times else []
        out.append({"frame": int(t_r * 10), "time": t_r, "detections": dets})
        t += step
    return out


def span(a, b, step=0.2):
    return {round(a + i * step, 2) for i in range(int(round((b - a) / step)))}


# --------------------------------------------------------------------------- scoring
def test_false_alarms_and_caught_moments():
    alerts = [{"start": 1, "end": 3}, {"start": 10, "end": 12}, {"start": 20, "end": 21}]
    ref = [{"start": 2, "end": 4}, {"start": 30, "end": 35}]
    s = score_video(alerts, ref, duration=3600)
    assert (s.alerts, s.false_alarms, s.caught, s.missed) == (3, 2, 1, 1)
    assert s.false_alarm_seconds == 3
    t = total([s, score_video([], [], 1800)])
    assert t["false_alarms_per_hour"] == pytest.approx(2 / 1.5, abs=0.1) and t["caught_share"] == 0.5


def test_rescoring_saved_frames_with_stricter_settings():
    frames = frames_with_hits(span(1.0, 3.0))                       # 10 hits in a row
    loose = alerts_from_frames(frames, ["smoking"], 10, 0.2, 0.5, 5, 10)
    assert len(loose) == 1 and loose[0].start == 1.0
    assert alerts_from_frames(frames, ["smoking"], 10, 0.2, 0.9, 5, 10) == []   # scores 0.8 < 0.9
    assert alerts_from_frames(frames, ["cigarette"], 10, 0.2, 0.5, 5, 10) == []  # not an alert class


def test_sweep_and_recommendation_keep_every_real_moment():
    # Real smoking at 1-3 s with strong boxes; a weaker false alarm at 6-7 s.
    strong = frames_with_hits(span(1.0, 3.0), score=0.9)
    weak = frames_with_hits(span(6.0, 7.0), score=0.55)
    frames = [{"frame": a["frame"], "time": a["time"], "detections": a["detections"] + b["detections"]}
              for a, b in zip(strong, weak)]
    v = TestVideo("v", 10.0, 0.2, [{"start": 1.0, "end": 3.0}], frames)
    cur, per_video = score_settings([v], ["smoking"], 0.5, 5, 10)
    assert (cur["false_alarms"], cur["caught"]) == (1, 1) and per_video[0]["alert_ranges"]
    rows = sweep([v], ["smoking"], lowest_threshold=0.5)
    assert min(r["threshold"] for r in rows) == 0.5                  # nothing below what was saved
    rec = recommend(rows, {"threshold": 0.5, "min_hits": 5, "window": 10})
    assert rec and rec["false_alarms"] == 0 and rec["caught"] == 1 and "1 fewer false alarms" in rec["reason"]
    # Fewest false alarms first, then the smallest change: "7 of 10" at the same score beats a higher score.
    assert (rec["threshold"], rec["min_hits"]) == (0.5, 7)
    # With no real moments in the test videos, "alert on nothing" would look perfect: no recommendation.
    empty = TestVideo("e", 10.0, 0.2, [], weak)
    assert recommend(sweep([empty], ["smoking"], 0.5), {"threshold": 0.5, "min_hits": 5, "window": 10}) is None


# --------------------------------------------------------------------------- hard negatives
def test_hard_negative_frames_are_saved_and_removed(tmp_path):
    video = make_video(tmp_path / "clip.mp4")
    root = hard_negatives.root_for(tmp_path, "smoking")
    times = hard_negatives.frame_times(frames_with_hits(span(0.0, 4.0), duration=4.0), 0.0, 4.0, {"smoking"}, 0.5)
    assert len(times) == hard_negatives.MAX_FRAMES_PER_ALERT and times[0] == 0.0 and times == sorted(times)
    names = hard_negatives.add_frames(root, "pred-a@1.00", video, times[:4], "Smoking")
    assert len(names) == 4 and all((root / "train" / n).is_file() for n in names)
    info = hard_negatives.info(root)
    assert info["images"] == 4 and info["alerts"] == 1 and info["lic"] == "grey"
    split = load_split(root, "train")
    assert len(split.images) == 4 and split.box_count == 0          # a COCO folder with nothing to find
    hard_negatives.add_frames(root, "pred-a@1.00", video, times[:2], "Smoking")   # marking again replaces
    assert hard_negatives.info(root)["images"] == 2
    assert hard_negatives.remove_source(root, "pred-a@1.00") == 2
    assert hard_negatives.info(root) is None and not list((root / "train").glob("*.jpg"))
    with pytest.raises(ValueError):
        hard_negatives.root_for(tmp_path, "../etc")


def test_extra_train_merges_hard_negatives_and_marks_the_license(tmp_path, coco_dataset):
    video = make_video(tmp_path / "clip.mp4")
    root = hard_negatives.root_for(tmp_path, "smoking")
    hard_negatives.add_frames(root, "s@1", video, [0.5, 1.5, 2.5], "Smoking")
    train = load_split(coco_dataset, "train")
    merged, notes = merge_extra(train, [root])
    assert len(merged.images) == len(train.images) + 3 and merged.box_count == train.box_count
    assert "3 without boxes" in notes[0]
    assert all(merged.image_path(img).is_file() for img in merged.images)
    assert len({img["id"] for img in merged.images}) == len(merged.images)

    cfg = {"task": "detection", "model": "rtdetr18", "dataset": "smoking", "data_path": str(coco_dataset),
           "extra_train": [{"path": str(root), "license": "Own footage", "lic": "grey"}]}
    run = resolve_run(parse_run_config(cfg), load_registry())
    assert run.license_class == "grey" and any("extra training images" in w for w in run.warnings)
    with pytest.raises(ConfigError, match="This machine"):
        resolve_run(parse_run_config({**cfg, "compute": "kaggle"}), load_registry())


# --------------------------------------------------------------------------- test videos and the video test
def test_test_video_store(tmp_path):
    video = make_video(tmp_path / "in" / "cam.mp4")
    root = video_tests.root_for(tmp_path, "smoking")
    e = video_tests.add_or_update(root, source="p1", name="cam.mp4", video=video, duration=4.0,
                                  reference=[{"start": 2.5, "end": 3.0}, {"start": 0.5, "end": 1.0},
                                             {"start": 0.8, "end": 1.2}])
    assert e["reference"] == [{"start": 0.5, "end": 1.2}, {"start": 2.5, "end": 3.0}]   # sorted and merged
    assert (root / e["video"]).is_file()
    again = video_tests.add_or_update(root, source="p1", name="cam", video=video, duration=4.0, reference=[])
    assert again["id"] == e["id"] and again["reference"] == [] and len(video_tests.load(root)) == 1
    with pytest.raises(ValueError):
        video_tests.clean_ranges([{"start": 3, "end": 2}])
    assert video_tests.remove(root, e["id"]) and not (root / e["video"]).exists()


class TimedDetector(Detector):
    """Sees 'smoking' in frames whose brightness is in `bright` (the synthetic clip's frames get brighter)."""

    labels = ["cigarette", "smoking"]
    source = "timed"

    def __init__(self, bright, score=0.8):
        self.bright, self.score, self.calls = bright, score, 0

    def detect(self, images, threshold=0.5):
        self.calls += len(images)
        return [[Detection("smoking", self.score, (0.0, 0.0, 5.0, 5.0))] if self.bright[0] <= img.mean() <= self.bright[1]
                else [] for img in images]


class FakeModel:
    def __init__(self, det):
        self.predictor, self.task, self.alert_classes = det, "detection", ["cigarette", "smoking"]


def test_video_test_scores_caches_and_rescores(tmp_path):
    from studio.runner.video_test import rescore, run_video_test

    run_dir = write_run(tmp_path / "runs" / "r1")
    tests_root = tmp_path / "tests"
    video = make_video(tmp_path / "cam.mp4", seconds=6, fps=10)      # frame i has brightness (6 i) % 255
    # Real smoking at 1-2.5 s (frames 10-25 -> brightness 60-150); the detector also fires at 4-5 s (240-255+).
    video_tests.add_or_update(tests_root, source="p", name="cam", video=video, duration=6.0,
                              reference=[{"start": 1.0, "end": 2.5}])
    det = TimedDetector((55, 155))
    result = run_video_test(run_dir, tests_root, progress=False, log=lambda _: None, load=lambda *_: FakeModel(det))
    cur = result["current"]["total"]
    assert (cur["reference"], cur["caught"], cur["false_alarms"]) == (1, 1, 0)
    assert (run_dir / "video_test.json").is_file() and result["sweep"]
    calls = det.calls
    run_video_test(run_dir, tests_root, progress=False, log=lambda _: None, load=lambda *_: FakeModel(det))
    assert det.calls == calls                                         # frames reused: the model didn't run again
    strict = rescore(result, run_dir, {"threshold": 0.9, "min_hits": 5, "window": 10})
    assert strict["current"]["total"]["caught"] == 0                 # boxes score 0.8: nothing passes 0.9
    assert strict["current"]["settings"]["threshold"] == 0.9


# --------------------------------------------------------------------------- the API
def _video_prediction(api, coco_dataset, tmp_path):
    from tests.test_backend_media import _finished_run

    _finished_run(api, coco_dataset)
    clip = make_video(tmp_path / "upload" / "cam.mp4", seconds=8, fps=10)
    job = api.post("/api/runs/r1/predict", files={"file": ("cam.mp4", clip.read_bytes(), "video/mp4")}).json()
    api.backend.worker.tick()
    out = Path(job["args"]["out"])
    frames = frames_with_hits(span(1.0, 2.0) | span(5.0, 6.0), duration=8.0)
    (out / "cam-detections.jsonl").write_text("".join(json.dumps(f) + "\n" for f in frames), encoding="utf-8")
    summary = {"input": str(out / "input" / "cam.mp4"), "video": {"fps": 10.0, "duration": 8.0, "width": 64,
                                                                    "height": 48},
               "settings": {"threshold": 0.5, "check_every_frames": 2, "checks_per_second": 5.0},
               "alert_classes": ["cigarette", "smoking"],
               "alerts": [{"start": 1.0, "end": 2.0}, {"start": 5.0, "end": 6.0}],
               "files": {"video": "cam-annotated.mp4", "detections": "cam-detections.jsonl"}}
    (out / "cam-segments.json").write_text(json.dumps(summary), encoding="utf-8")
    fake().codes[fake().started[-1].id] = 0
    api.backend.worker.tick()
    return job["id"], out


def test_checking_alerts_feeds_hard_negatives_and_a_test_video(api, coco_dataset, tmp_path):
    job_id, out = _video_prediction(api, coco_dataset, tmp_path)
    fb = api.get(f"/api/jobs/{job_id}/feedback").json()
    assert fb["unchecked"] == 2 and fb["hard_negatives"] is None and fb["test_video"] is None

    assert api.post(f"/api/jobs/{job_id}/test-video").status_code == 409             # not every alert checked
    fb = api.put(f"/api/jobs/{job_id}/feedback/alert", json={"start": 5.0, "verdict": "false_alarm"}).json()
    assert fb["alerts"] == {"5.00": "false_alarm"} and fb["hard_negatives"]["images"] == 5
    assert fb["frames_added"] == {"5.00": 5}
    ds = next(d for d in api.get("/api/datasets").json() if d["id"] == "smoking")
    assert ds["hard_negatives"]["images"] == 5                                     # the Train screen sees them
    fb = api.put(f"/api/jobs/{job_id}/feedback/alert", json={"start": 5.0, "verdict": "correct"}).json()
    assert fb["hard_negatives"] is None                                            # changed its mind: frames go
    api.put(f"/api/jobs/{job_id}/feedback/alert", json={"start": 5.0, "verdict": "false_alarm"})
    api.put(f"/api/jobs/{job_id}/feedback/alert", json={"start": 1.0, "verdict": "correct"})
    assert api.put(f"/api/jobs/{job_id}/feedback/alert", json={"start": 9.9, "verdict": "correct"}).status_code == 404
    fb = api.put(f"/api/jobs/{job_id}/feedback/missed", json={"missed": [{"start": 7.0, "end": 9.0}]}).json()
    assert fb["missed"] == [{"start": 7.0, "end": 8.0}]                            # clipped to the video
    assert api.put(f"/api/jobs/{job_id}/feedback/missed",
                   json={"missed": [{"start": 3, "end": 2}]}).status_code == 422

    test = api.post(f"/api/jobs/{job_id}/test-video").json()
    assert test["reference"] == [{"start": 1.0, "end": 2.0}, {"start": 7.0, "end": 8.0}]
    assert api.get(f"/api/jobs/{job_id}/feedback").json()["test_video"]["id"] == test["id"]
    assert [t["id"] for t in api.get("/api/video-tests/smoking").json()] == [test["id"]]

    vt = api.get("/api/runs/r1/video-test").json()
    assert vt["tests"] == 1 and vt["result"] is None
    job = api.post("/api/runs/r1/video-test").json()
    assert job["kind"] == "videotest"
    api.backend.worker.tick()
    cmd = fake().started[-1].command
    assert cmd[:2] == ["video-test", str(api.backend.home / "runs" / "r1")] and "--tests" in cmd

    assert api.delete(f"/api/video-tests/smoking/{test['id']}").json() == {"removed": test["id"]}
    assert api.delete("/api/video-tests/smoking/nope").status_code == 404


def test_alert_settings_are_kept_for_the_model(api, coco_dataset):
    from tests.test_backend_media import _finished_run

    folder = _finished_run(api, coco_dataset)
    assert api.put("/api/runs/r1/alert-settings", json={"threshold": 0.7, "min_hits": 7, "window": 10}).status_code == 200
    assert json.loads((folder / "run.json").read_text())["alert_settings"] == {"threshold": 0.7, "min_hits": 7,
                                                                                "window": 10}
    assert api.put("/api/runs/r1/alert-settings",
                   json={"threshold": 0.7, "min_hits": 11, "window": 10}).status_code == 422
    # A prediction without an explicit score uses them (the worker leaves --conf out).
    job = api.post("/api/runs/r1/predict", files={"file": ("a.jpg", b"x", "image/jpeg")}).json()
    api.backend.worker.tick()
    assert "--conf" not in fake().started[-1].command and job["conf"] is None


def test_predict_uses_the_models_alert_settings():
    from studio.inference.models import LoadedModel

    m = LoadedModel(None, "run", Path("."), "detection", "green", None, {"threshold": 0.7, "min_hits": 8})
    assert (m.alert_setting("threshold"), m.alert_setting("min_hits"), m.alert_setting("window")) == (0.7, 8, 10)
    assert LoadedModel(None, "run", Path("."), "detection", "green", None).alert_setting("threshold") == 0.5
