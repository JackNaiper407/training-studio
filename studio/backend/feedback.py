"""Routes for checking a model's video alerts and the video test.

Try it: each alert of a video prediction can be marked correct or a false alarm (a false alarm saves its frames as
hard negatives for the run's dataset), moments the model missed can be added, and once every alert is checked the
video can become a test video. Evaluate: run the video test on a run, see the result, and keep the suggested alert
settings for the model.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Callable, Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from studio.backend.runs import read_json
from studio.data import hard_negatives, video_tests

FEEDBACK_FILE = "feedback.json"
Verdict = Literal["correct", "false_alarm"]


class AlertVerdict(BaseModel):
    start: float
    verdict: Verdict | None = None      # None clears it


class TimeRange(BaseModel):
    start: float = Field(ge=0)
    end: float = Field(gt=0)


class MissedBody(BaseModel):
    missed: list[TimeRange]


class TestVideoBody(BaseModel):
    name: str | None = None


class AlertSettingsBody(BaseModel):
    threshold: float = Field(ge=0.05, le=0.99)
    min_hits: int = Field(ge=1, le=60)
    window: int = Field(ge=1, le=60)


def _key(start: float) -> str:
    return f"{start:.2f}"


def _write_json(path: Path, data: Any) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def add_feedback_routes(app: FastAPI, backend, job_view: Callable[[int], dict[str, Any]]) -> None:
    home = backend.home

    def video_prediction(job_id: int) -> tuple[Any, Path, dict[str, Any], str, str]:
        """(job, output folder, segments summary, dataset id, dataset name) of a finished video prediction."""
        job = backend.store.get(job_id)
        if job is None or job.kind != "predict":
            raise HTTPException(404, {"message": f"no prediction job {job_id}"})
        if job.status != "finished" or job.args.get("media") != "video":
            raise HTTPException(409, {"message": "alerts can only be checked on a finished video prediction"})
        out = Path(job.args["out"])
        summary = read_json(out / f"{Path(job.args['input']).stem}-segments.json")
        if summary is None:
            raise HTTPException(404, {"message": "this prediction's results are missing"})
        info = read_json(job.run_dir / "run.json") or {}
        ds_id = (info.get("dataset") or {}).get("id")
        if not ds_id:
            raise HTTPException(422, {"message": "this run's dataset isn't in the registry, so there's nowhere to "
                                                 "keep its hard negatives and test videos"})
        entry = backend.registry.dataset(ds_id)
        return job, out, summary, ds_id, entry.name if entry else ds_id

    def read_feedback(out: Path) -> dict[str, Any]:
        fb = read_json(out / FEEDBACK_FILE) or {}
        return {"alerts": dict(fb.get("alerts") or {}), "missed": list(fb.get("missed") or [])}

    def feedback_view(job, out: Path, summary: dict, ds_id: str) -> dict[str, Any]:
        fb = read_feedback(out)
        tests_root = video_tests.root_for(home, ds_id)
        test = next((t for t in video_tests.load(tests_root) if t.get("source") == out.name), None)
        alerts = summary.get("alerts") or []
        return {
            **fb,
            "dataset": ds_id,
            "unchecked": sum(1 for a in alerts if _key(a["start"]) not in fb["alerts"]),
            "hard_negatives": hard_negatives.info(hard_negatives.root_for(home, ds_id)),
            "frames_added": (read_json(hard_negatives.root_for(home, ds_id) / hard_negatives.META) or {})
            .get("sources", {}),
            "test_video": test,
        }

    @app.get("/api/jobs/{job_id}/feedback")
    def get_feedback(job_id: int):
        job, out, summary, ds_id, _ = video_prediction(job_id)
        view = feedback_view(job, out, summary, ds_id)
        prefix = f"{out.name}@"
        view["frames_added"] = {k[len(prefix):]: len(v) for k, v in view["frames_added"].items() if k.startswith(prefix)}
        return view

    @app.put("/api/jobs/{job_id}/feedback/alert")
    def set_alert_verdict(job_id: int, body: AlertVerdict):
        """Mark one alert correct or a false alarm (or clear it). A false alarm's frames become hard negatives."""
        job, out, summary, ds_id, ds_name = video_prediction(job_id)
        alert = next((a for a in summary.get("alerts") or [] if _key(a["start"]) == _key(body.start)), None)
        if alert is None:
            raise HTTPException(404, {"message": f"no alert starting at {body.start:.2f} s in this prediction"})
        fb = read_feedback(out)
        key = _key(alert["start"])
        if body.verdict is None:
            fb["alerts"].pop(key, None)
        else:
            fb["alerts"][key] = body.verdict
        neg_root = hard_negatives.root_for(home, ds_id)
        source = f"{out.name}@{key}"
        try:
            if body.verdict == "false_alarm":
                frames_file = out / summary["files"]["detections"]
                frames = [json.loads(line) for line in frames_file.read_text(encoding="utf-8").splitlines()
                          if line.strip()] if frames_file.is_file() else []
                times = hard_negatives.frame_times(frames, alert["start"], alert["end"],
                                                   set(summary.get("alert_classes") or []),
                                                   float(summary.get("settings", {}).get("threshold", 0.5)))
                hard_negatives.add_frames(neg_root, source, Path(job.args["input"]), times, ds_name)
            else:
                hard_negatives.remove_source(neg_root, source, ds_name)
        except (ValueError, OSError) as e:
            raise HTTPException(422, {"message": f"couldn't save the frames: {e}"}) from None
        _write_json(out / FEEDBACK_FILE, fb)
        return get_feedback(job_id)

    @app.put("/api/jobs/{job_id}/feedback/missed")
    def set_missed(job_id: int, body: MissedBody):
        """The moments the model should have alerted on but didn't (they count as real moments in a test video)."""
        job, out, summary, ds_id, _ = video_prediction(job_id)
        try:
            missed = video_tests.clean_ranges([r.model_dump() for r in body.missed],
                                              (summary.get("video") or {}).get("duration"))
        except ValueError as e:
            raise HTTPException(422, {"message": str(e)}) from None
        fb = read_feedback(out)
        fb["missed"] = missed
        _write_json(out / FEEDBACK_FILE, fb)
        return get_feedback(job_id)

    @app.post("/api/jobs/{job_id}/test-video", status_code=201)
    def make_test_video(job_id: int, body: TestVideoBody | None = None):
        """Keep this video as a test video: real moments = alerts marked correct + missed moments."""
        job, out, summary, ds_id, _ = video_prediction(job_id)
        fb = read_feedback(out)
        alerts = summary.get("alerts") or []
        unchecked = [a for a in alerts if _key(a["start"]) not in fb["alerts"]]
        if unchecked:
            raise HTTPException(409, {"message": f"check every alert first: {len(unchecked)} of {len(alerts)} "
                                                 f"aren't marked correct or false alarm yet"})
        reference = [{"start": a["start"], "end": a["end"]} for a in alerts
                     if fb["alerts"].get(_key(a["start"])) == "correct"] + fb["missed"]
        name = (body.name if body and body.name else None) or job.args.get("name") or Path(job.args["input"]).name
        try:
            entry = video_tests.add_or_update(video_tests.root_for(home, ds_id), source=out.name, name=name,
                                              video=Path(job.args["input"]),
                                              duration=float(summary["video"]["duration"]), reference=reference)
        except (ValueError, OSError) as e:
            raise HTTPException(422, {"message": str(e)}) from None
        return entry

    @app.get("/api/video-tests/{dataset_id}")
    def list_video_tests(dataset_id: str):
        try:
            return video_tests.load(video_tests.root_for(home, dataset_id))
        except ValueError as e:
            raise HTTPException(422, {"message": str(e)}) from None

    @app.delete("/api/video-tests/{dataset_id}/{test_id}")
    def delete_video_test(dataset_id: str, test_id: str):
        try:
            removed = video_tests.remove(video_tests.root_for(home, dataset_id), test_id)
        except ValueError as e:
            raise HTTPException(422, {"message": str(e)}) from None
        if not removed:
            raise HTTPException(404, {"message": f"no test video '{test_id}'"})
        return {"removed": test_id}

    @app.get("/api/hard-negatives/{dataset_id}")
    def get_hard_negatives(dataset_id: str):
        try:
            return hard_negatives.info(hard_negatives.root_for(home, dataset_id)) or {"images": 0}
        except ValueError as e:
            raise HTTPException(422, {"message": str(e)}) from None

    # ------------------------------------------------------------------ Evaluate: the video test
    def detection_run(run_id: str) -> tuple[Path, dict[str, Any]]:
        run_dir = backend.run_dir(run_id)
        info = read_json(run_dir / "run.json") or {}
        if info.get("status") != "finished" or not (run_dir / "model").is_dir():
            raise HTTPException(409, {"message": "this needs a finished run with a trained model"})
        if info.get("task") != "detection":
            raise HTTPException(422, {"message": f"the video test is for detection runs, not '{info.get('task')}'"})
        return run_dir, info

    @app.get("/api/runs/{run_id}/video-test")
    def get_video_test(run_id: str):
        run_dir = backend.run_dir(run_id)
        info = read_json(run_dir / "run.json") or {}
        ds_id = (info.get("dataset") or {}).get("id")
        tests = video_tests.load(video_tests.root_for(home, ds_id)) if ds_id else []
        jobs = backend.store.list(run_id=run_id, kind=("videotest",))
        return {"result": read_json(run_dir / "video_test.json"), "tests": len(tests),
                "test_minutes": round(sum(t.get("duration", 0) for t in tests) / 60, 1),
                "job": job_view(jobs[-1].id) if jobs else None, "dataset": ds_id,
                "alert_settings": info.get("alert_settings")}

    @app.post("/api/runs/{run_id}/video-test", status_code=202)
    def start_video_test(run_id: str):
        run_dir, info = detection_run(run_id)
        ds_id = (info.get("dataset") or {}).get("id")
        if not ds_id or not video_tests.load(video_tests.root_for(home, ds_id)):
            raise HTTPException(409, {"message": "there are no test videos yet. On Try it, check every alert of a "
                                                 "video, then press 'Use as a test video'."})
        active = [j for j in backend.store.list(run_id=run_id, kind=("videotest",)) if j.active]
        if active:
            return job_view(active[-1].id)
        job = backend.store.add("videotest", run_id, run_dir, backend.local_compute(),
                                {"tests": str(video_tests.root_for(home, ds_id))}, log_path=run_dir / "video-test.log")
        return job_view(job.id)

    @app.put("/api/runs/{run_id}/alert-settings")
    def set_alert_settings(run_id: str, body: AlertSettingsBody):
        """The video alert settings this model uses from now on (Try it, `studio predict`)."""
        run_dir, info = detection_run(run_id)
        if body.min_hits > body.window:
            raise HTTPException(422, {"message": "min_hits can't be more than window"})
        info["alert_settings"] = body.model_dump()
        _write_json(run_dir / "run.json", info)
        result = read_json(run_dir / "video_test.json")
        if result:  # re-score the saved video test with the new settings, so Evaluate shows them right away
            from studio.runner.video_test import rescore

            _write_json(run_dir / "video_test.json", rescore(result, run_dir, info["alert_settings"]))
        return {"alert_settings": info["alert_settings"]}
