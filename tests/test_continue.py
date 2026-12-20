"""Improving a trained model: `start_from` (begin from a finished run's weights) and extra datasets checks."""

import json

import pytest

from studio.core.config import ConfigError
from studio.runner.train import prepare, train
from tests.test_train import config

FAST = {"epochs": 1, "batch": 3, "imgsz": 512, "warmup": 0, "patience": 0}


@pytest.fixture(scope="module")
def first_run(tiny_detector, tmp_path_factory):
    from tests.conftest import make_coco_dataset

    root = tmp_path_factory.mktemp("continue")
    data = make_coco_dataset(root / "data")
    result = train(config(tiny_detector, data, root / "runs", settings=FAST), log=lambda _: None, progress=False)
    return result.run_dir, data, root


def test_training_more_from_a_finished_run(tiny_detector, first_run):
    run_dir, data, root = first_run
    lines = []
    result = train(config(tiny_detector, data, root / "runs", settings=FAST, start_from=str(run_dir)),
                   log=lines.append, progress=False)
    info = json.loads((result.run_dir / "run.json").read_text())
    assert info["status"] == "finished" and info["start_from"] == str(run_dir)
    assert any("Starting from the trained model" in line for line in lines)
    assert (result.run_dir / "model" / "config.json").is_file()


def test_start_from_is_checked_before_training(tiny_detector, first_run, tmp_path):
    run_dir, data, root = first_run
    with pytest.raises(ConfigError, match="not a run folder"):
        prepare(config(tiny_detector, data, root / "runs", start_from=str(tmp_path)))
    unfinished = tmp_path / "half"
    unfinished.mkdir()
    (unfinished / "run.json").write_text(json.dumps({"status": "stopped", "task": "detection"}), encoding="utf-8")
    with pytest.raises(ConfigError, match="hasn't finished"):
        prepare(config(tiny_detector, data, root / "runs", start_from=str(unfinished)))
    other = config(tiny_detector, data, root / "runs", start_from=str(run_dir))
    other.model.ref = "PekingU/rtdetr_v2_r50vd"                                   # a different architecture
    with pytest.raises(ConfigError, match="same one"):
        prepare(other)
    with pytest.raises(ConfigError, match="This machine"):
        prepare(config(tiny_detector, data, root / "runs", start_from=str(run_dir), compute="kaggle"))


def test_start_from_carries_the_license_class(tiny_detector, first_run, tmp_path):
    import shutil

    run_dir, data, root = first_run
    marked = tmp_path / "yellow-run"
    shutil.copytree(run_dir, marked)
    info = json.loads((marked / "run.json").read_text())
    (marked / "run.json").write_text(json.dumps({**info, "license_class": "yellow"}), encoding="utf-8")
    run = prepare(config(tiny_detector, data, root / "runs", start_from=str(marked)))
    assert run.license_class == "yellow" and any("starts from" in w for w in run.warnings)


def test_missing_extra_dataset_folder_is_reported(tiny_detector, first_run):
    _, data, root = first_run
    with pytest.raises(ConfigError, match="extra_train\\[0\\]: folder not found"):
        prepare(config(tiny_detector, data, root / "runs", extra_train=[{"path": "data/nope", "lic": "green"}]))


def test_two_runs_of_one_config_in_the_same_second_get_their_own_folders(tiny_detector, first_run, monkeypatch):
    import datetime as dt

    import studio.runner.train as runner

    _, data, root = first_run
    frozen = dt.datetime(2026, 12, 20, 12, 0, 0)

    class Frozen(dt.datetime):
        @classmethod
        def now(cls, tz=None):
            return frozen

    monkeypatch.setattr(runner, "datetime", Frozen)
    cfg = config(tiny_detector, data, root / "same-second", settings=FAST, name="same")
    a = train(cfg, log=lambda _: None, progress=False).run_dir
    b = train(cfg, log=lambda _: None, progress=False).run_dir
    assert a.name == "same-20261220-120000" and b.name == "same-20261220-120000-2"
