"""progress.json and the clean stop (the backend's Stop button), on CPU with the tiny model.

The tiny dataset has 6 training images and batch 2: 3 steps per epoch.
"""

import json

from test_train import config

from studio.cli import main
from studio.runner.progress import ProgressWriter, read_progress, request_stop
from studio.runner.train import train

QUIET = {"log": lambda _: None, "progress": False}


def stop_at(monkeypatch, step):
    """Request a stop (as the backend does: a .stop file in the run folder) once training reaches `step`."""
    from transformers import TrainerCallback

    import studio.plugins.frameworks.hf.common as det

    original = det.callbacks

    def callbacks(ctx, patience):
        class PressStop(TrainerCallback):
            def on_step_begin(self, args, state, control, **kw):
                if state.global_step + 1 >= step:
                    request_stop(ctx.run_dir)

        return [PressStop(), *original(ctx, patience)]

    monkeypatch.setattr(det, "callbacks", callbacks)


def test_finished_run_writes_progress(tiny_detector, coco_dataset, tmp_path):
    r = train(config(tiny_detector, coco_dataset, tmp_path / "runs"), **QUIET)
    p = read_progress(r.run_dir)
    assert p["phase"] == "done"
    assert p["step"] == p["total_steps"] == 6 and p["percent"] == 100.0
    assert p["epochs"] == 2 and "eval_loss" in p


def test_stop_saves_a_checkpoint_and_resume_finishes(tiny_detector, coco_dataset, tmp_path, monkeypatch):
    cfg = config(tiny_detector, coco_dataset, tmp_path / "runs",
                 settings={"epochs": 3, "batch": 2, "imgsz": 512, "warmup": 0, "patience": 0})
    stop_at(monkeypatch, 2)
    r = train(cfg, **QUIET)
    monkeypatch.undo()

    assert r.status == "stopped"
    d = r.run_dir
    info = json.loads((d / "run.json").read_text(encoding="utf-8"))
    assert info["status"] == "stopped" and "--resume" in info["error"]
    assert (d / "checkpoints" / "checkpoint-2").is_dir()          # saved at the stop, mid-epoch
    rows = [json.loads(x) for x in (d / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert not any("eval_loss" in row for row in rows)            # no validation pass on the way out
    assert read_progress(d)["phase"] == "stopped"
    assert not (d / "eval.json").exists()

    r2 = train(resume=d, **QUIET)
    assert r2.status == "finished", r2.error
    info = json.loads((d / "run.json").read_text(encoding="utf-8"))
    assert info["resumes"][0]["from_step"] == 2
    assert info["train"]["steps"] == 9
    assert not (d / ".stop").exists()
    assert read_progress(d)["phase"] == "done"


def test_new_run_into_a_given_folder(tiny_detector, coco_dataset, tmp_path):
    target = tmp_path / "chosen" / "my-run"
    r = train(config(tiny_detector, coco_dataset, tmp_path / "runs"), run_dir=target, **QUIET)
    assert r.status == "finished" and r.run_dir == target
    assert not (tmp_path / "runs").exists()   # output_dir isn't used when the folder is given
    # A folder that already holds a run is refused.
    assert main(["train", str(target / "config.yaml"), "--run-dir", str(target)]) == 1


def test_progress_writer_time_left(tmp_path, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("studio.runner.progress.time.time", lambda: clock[0])
    w = ProgressWriter(tmp_path, min_interval=0)
    w.update(phase="training", step=40, total_steps=100)   # resumed at step 40
    clock[0] = 110.0
    w.update(step=50)                                        # 10 steps in 10 s
    p = read_progress(tmp_path)
    assert p["seconds_per_step"] == 1.0 and p["eta_seconds"] == 50 and p["percent"] == 50.0


def test_stop_pressed_while_starting_up_is_kept_but_old_ones_are_not(tiny_detector, coco_dataset, tmp_path):
    import os
    import time

    target = tmp_path / "runs" / "starting"
    request_stop(target)                       # before the run folder even exists
    early = time.time() - 5                    # pressed while Python was still starting up
    os.utime(target / ".stop", (early, early))
    r = train(config(tiny_detector, coco_dataset, tmp_path / "x"), run_dir=target, **QUIET)
    assert r.status == "stopped"
    assert (target / "checkpoints" / "checkpoint-1").is_dir()

    # A stop request left from an earlier session (older than this one) doesn't stop the resumed run.
    request_stop(target)
    old = time.time() - 60
    os.utime(target / ".stop", (old, old))
    r = train(resume=target, **QUIET)
    assert r.status == "finished", r.error
    assert not (target / ".stop").exists()


def test_stale_stop_is_judged_by_the_runs_last_progress_not_the_clock(tmp_path):
    import os

    from studio.runner.progress import PROGRESS_FILE, clear_stale_stop

    run = tmp_path / "run"
    request_stop(run)
    clear_stale_stop(run)                      # new run: no earlier session, so the request stays
    assert (run / ".stop").exists()

    (run / PROGRESS_FILE).write_text("{}", encoding="utf-8")
    os.utime(run / ".stop", (1000, 1000))      # older than the earlier session's last progress
    os.utime(run / PROGRESS_FILE, (2000, 2000))
    clear_stale_stop(run)
    assert not (run / ".stop").exists()

    request_stop(run)                          # newer than that: pressed for this session, kept
    os.utime(run / ".stop", (3000, 3000))
    clear_stale_stop(run)
    assert (run / ".stop").exists()
