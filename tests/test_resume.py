"""`studio train --resume`: continue a run that stopped partway, from its last complete checkpoint.

The test dataset has 6 training images; with batch 2 that is 3 steps per epoch, so 3 epochs = 9 steps and the
checkpoints are checkpoint-3, checkpoint-6 and checkpoint-9.
"""

import json

import pytest

from studio.cli import main
from studio.core.config import ConfigError
from studio.runner.resume import RunBusy, RunLock, checkpoint_problem
from studio.runner.train import train
from test_train import config

QUIET = {"log": lambda _: None, "progress": False}


def interrupt(monkeypatch, *, after_save_at=None, at_step=None):
    """Make the next training stop like a power cut: right after the checkpoint at `after_save_at` is written,
    or at `at_step` before any checkpoint exists."""
    from transformers import TrainerCallback

    import studio.plugins.frameworks.hf.detection as det

    original = det._callbacks

    class PowerCut(TrainerCallback):
        def on_save(self, args, state, control, **kw):
            if after_save_at is not None and state.global_step >= after_save_at:
                raise KeyboardInterrupt

        def on_step_end(self, args, state, control, **kw):
            if at_step is not None and state.global_step >= at_step:
                raise KeyboardInterrupt

    monkeypatch.setattr(det, "_callbacks", lambda ctx, patience: original(ctx, patience) + [PowerCut()])
    return lambda: monkeypatch.setattr(det, "_callbacks", original)  # power back on


def stopped_run(tiny_detector, coco_dataset, tmp_path, monkeypatch, **where):
    cfg = config(tiny_detector, coco_dataset, tmp_path / "runs", settings={"epochs": 3, "batch": 2, "imgsz": 512})
    interrupt(monkeypatch, **where)
    with pytest.raises(KeyboardInterrupt):
        train(cfg, **QUIET)
    monkeypatch.undo()
    (run_dir,) = (tmp_path / "runs").iterdir()
    # A power cut leaves the run looking like it's still running, with no end time.
    info = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert info["status"] == "stopped"
    info.update(status="running")
    for k in ("finished", "seconds", "error"):
        info.pop(k, None)
    (run_dir / "run.json").write_text(json.dumps(info), encoding="utf-8")
    return run_dir


def rows(run_dir):
    out = []
    for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines():
        out.append(json.loads(line))
    return out


def test_resume_continues_from_the_last_checkpoint(tiny_detector, coco_dataset, tmp_path, monkeypatch):
    run_dir = stopped_run(tiny_detector, coco_dataset, tmp_path, monkeypatch, after_save_at=6)
    assert sorted(p.name for p in (run_dir / "checkpoints").iterdir()) == ["checkpoint-3", "checkpoint-6"]
    # Rows logged after the last checkpoint (and a line cut off by the power cut) must not survive the resume.
    with (run_dir / "metrics.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"step": 7, "loss": 123.0}) + "\n" + '{"step": 8, "lo')

    result = train(resume=run_dir, **QUIET)
    assert result.status == "finished", result.error
    assert result.run_dir == run_dir
    assert len(list((tmp_path / "runs").iterdir())) == 1          # same folder, no new run
    assert not (run_dir / "checkpoints").exists()                 # cleaned up at the end as usual

    info = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert info["status"] == "finished"
    assert info["resumes"] == [{**info["resumes"][0], "from_step": 6, "checkpoint": "checkpoint-6", "device": "cpu"}]
    assert info["train"]["steps"] == 9                            # 3 epochs in total, not 3 more
    assert (run_dir / "eval.json").exists() and (run_dir / "model" / "config.json").exists()

    metrics = rows(run_dir)
    assert [r["step"] for r in metrics if "eval_loss" in r] == [3, 6, 9]
    assert all(r.get("loss") != 123.0 for r in metrics)


def test_an_incomplete_checkpoint_is_skipped(tiny_detector, coco_dataset, tmp_path, monkeypatch):
    run_dir = stopped_run(tiny_detector, coco_dataset, tmp_path, monkeypatch, after_save_at=6)
    weights = run_dir / "checkpoints" / "checkpoint-6" / "model.safetensors"
    data = weights.read_bytes()
    weights.write_bytes(data[: len(data) // 2])                   # cut off mid-write
    assert "incomplete" in checkpoint_problem(weights.parent)

    messages = []
    result = train(resume=run_dir, log=messages.append, progress=False)
    assert result.status == "finished", result.error
    info = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert info["resumes"][0]["from_step"] == 3 and info["train"]["steps"] == 9
    assert any("checkpoint-6 can't be used" in m and "broken-checkpoint-6" in m for m in messages)


def test_stopped_in_the_first_epoch_starts_over_in_the_same_folder(tiny_detector, coco_dataset, tmp_path,
                                                                   monkeypatch):
    run_dir = stopped_run(tiny_detector, coco_dataset, tmp_path, monkeypatch, at_step=1)
    assert not any((run_dir / "checkpoints").glob("checkpoint-*"))
    result = train(resume=run_dir, **QUIET)
    assert result.status == "finished", result.error
    info = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert info["resumes"][0]["from_step"] == 0 and info["train"]["steps"] == 9


def test_resume_from_the_command_line(tiny_detector, coco_dataset, tmp_path, monkeypatch, capsys):
    run_dir = stopped_run(tiny_detector, coco_dataset, tmp_path, monkeypatch, after_save_at=3)
    assert main(["train", "--resume", str(run_dir)]) == 0
    assert "Done. Scores on the test split" in capsys.readouterr().out
    assert main(["train", "some.yaml", "--resume", str(run_dir)]) == 1   # one or the other


def test_a_finished_run_is_not_resumed(tiny_detector, coco_dataset, tmp_path):
    cfg = config(tiny_detector, coco_dataset, tmp_path / "runs", settings={"epochs": 1, "batch": 3, "imgsz": 512})
    result = train(cfg, **QUIET)
    with pytest.raises(ConfigError, match="already finished"):
        train(resume=result.run_dir, **QUIET)


def test_a_run_being_trained_elsewhere_is_not_resumed(tiny_detector, coco_dataset, tmp_path, monkeypatch):
    run_dir = stopped_run(tiny_detector, coco_dataset, tmp_path, monkeypatch, after_save_at=3)
    with RunLock(run_dir):                       # another `studio train` process holds the folder
        with pytest.raises(RunBusy):
            train(resume=run_dir, **QUIET)
    assert train(resume=run_dir, **QUIET).status == "finished"   # free again once it's released


def test_checkpoint_checks(tmp_path):
    ckpt = tmp_path / "checkpoint-5"
    ckpt.mkdir()
    assert "trainer_state.json" in checkpoint_problem(ckpt)
    (ckpt / "trainer_state.json").write_text("{}", encoding="utf-8")
    assert checkpoint_problem(ckpt) == "no model weights"


def test_mlflow_continues_the_same_run_after_a_resume(tiny_detector, coco_dataset, tmp_path, monkeypatch):
    pytest.importorskip("mlflow")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    cfg = config(tiny_detector, coco_dataset, tmp_path / "runs", tracking="mlflow",
                 settings={"epochs": 2, "batch": 2, "imgsz": 512})
    power_back = interrupt(monkeypatch, after_save_at=3)
    with pytest.raises(KeyboardInterrupt):
        train(cfg, **QUIET)
    power_back()
    (run_dir,) = (tmp_path / "runs").iterdir()
    first_id = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))["tracking"]["mlflow_run_id"]

    result = train(resume=run_dir, **QUIET)
    assert result.status == "finished", result.error
    assert json.loads((run_dir / "run.json").read_text(encoding="utf-8"))["tracking"]["mlflow_run_id"] == first_id

    import mlflow

    runs = mlflow.search_runs(experiment_names=["detection"])
    assert list(runs["run_id"]) == [first_id] and "metrics.test_mAP50" in runs.columns
