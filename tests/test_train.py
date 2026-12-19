"""End-to-end smoke test of `studio train` on CPU: tiny random detector + tiny synthetic dataset.

It proves the whole pipeline runs (load -> augment -> train -> pick best epoch -> save -> evaluate -> files),
not that the model is any good; real accuracy needs a real dataset (see README).
"""

import json

import pytest
import yaml

from studio.cli import main
from studio.core.config import ConfigError, parse_run_config
from studio.plugins.frameworks import PluginNotAvailable
from studio.runner.train import prepare, train


def config(tiny_detector, data, out, **overrides):
    cfg = {
        "version": 1,
        "task": "detection",
        "model": {"ref": str(tiny_detector), "plugin": "hf", "license": "Apache-2.0", "lic": "green"},
        "dataset": {"path": str(data), "format": "COCO JSON", "license": "CC BY 4.0", "lic": "green"},
        "device": "cpu",
        "preset": "fast",
        "settings": {"epochs": 2, "batch": 2, "imgsz": 512, "warmup": 0, "patience": 0},
        "output_dir": str(out),
        "tracking": "none",
    }
    cfg.update(overrides)
    return parse_run_config(cfg)


def test_train_end_to_end_on_cpu(tiny_detector, coco_dataset, tmp_path):
    result = train(config(tiny_detector, coco_dataset, tmp_path / "runs"), log=lambda _: None, progress=False)
    assert result.status == "finished", result.error
    d = result.run_dir

    for f in ("config.yaml", "run.json", "eval.json", "metrics.jsonl", "LICENSE-NOTE.txt", "model/config.json"):
        assert (d / f).exists(), f
    assert not (d / "checkpoints").exists()  # cleaned up; the best epoch is in model/

    run = json.loads((d / "run.json").read_text(encoding="utf-8"))
    assert run["status"] == "finished"
    assert run["device"]["type"] == "cpu"
    assert run["license_class"] == "green"
    assert run["train"]["labels"] == ["cigarette", "smoking"]   # parent category dropped
    assert run["train"]["best_epoch_checkpoint"].startswith("checkpoint-")
    assert run["settings"]["epochs"] == 2 and run["settings"]["aug"] == "standard"

    ev = json.loads((d / "eval.json").read_text(encoding="utf-8"))
    assert ev["split"] == "test" and ev["images"] == 3
    assert set(ev["metrics"]) == {"mAP50", "mAP50-95", "Precision", "Recall"}  # = registry task metrics
    assert set(ev["per_class"]) == {"cigarette", "smoking"}

    model_cfg = json.loads((d / "model" / "config.json").read_text(encoding="utf-8"))
    assert model_cfg["id2label"] == {"0": "cigarette", "1": "smoking"}

    losses = [json.loads(line) for line in (d / "metrics.jsonl").read_text(encoding="utf-8").splitlines()]
    assert any("loss" in row for row in losses) and any("eval_loss" in row for row in losses)

    # The saved config can be run again as-is.
    assert yaml.safe_load((d / "config.yaml").read_text(encoding="utf-8"))["task"] == "detection"


def test_no_test_split_scores_on_valid(tiny_detector, tmp_path):
    from conftest import make_coco_dataset

    data = make_coco_dataset(tmp_path / "data", counts={"train": 4, "val": 2})
    cfg = config(tiny_detector, data, tmp_path / "runs", settings={"epochs": 1, "batch": 2, "imgsz": 512, "aug": "none"})
    result = train(cfg, log=lambda _: None, progress=False)
    assert result.status == "finished", result.error
    assert result.eval["split"] == "valid" and "note" in result.eval


def test_problems_are_caught_before_training(tiny_detector, tmp_path):
    with pytest.raises(ConfigError, match="folder not found"):
        prepare(config(tiny_detector, tmp_path / "missing", tmp_path / "runs"))
    cfg = config(tiny_detector, tmp_path, tmp_path / "runs")
    cfg.dataset.format = "YOLO txt"
    with pytest.raises(ConfigError, match="can't be read yet"):
        prepare(cfg)
    assert not (tmp_path / "runs").exists()  # nothing written


def test_plugin_without_implementation(coco_dataset, tmp_path):
    cfg = parse_run_config({
        "task": "detection", "model": "yolo26s", "dataset": {"path": str(coco_dataset), "format": "COCO JSON"},
        "output_dir": str(tmp_path / "runs"), "tracking": "none",
    })
    with pytest.raises(PluginNotAvailable, match="can't train yet"):
        train(cfg, log=lambda _: None)


def test_cli_data_check(coco_dataset, capsys):
    assert main(["data", "check", str(coco_dataset)]) == 0
    out = capsys.readouterr().out
    assert "cigarette" in out and "smoking-parent" in out


def test_cli_train(tiny_detector, coco_dataset, tmp_path, capsys, monkeypatch):
    cfg = config(tiny_detector, coco_dataset, tmp_path / "runs", settings={"epochs": 1, "batch": 3, "imgsz": 512})
    f = tmp_path / "run.yaml"
    f.write_text(yaml.safe_dump(cfg.model_dump(by_alias=True, exclude_none=True)), encoding="utf-8")
    assert main(["train", str(f)]) == 0
    out = capsys.readouterr().out
    assert "Done. Scores on the test split" in out and "mAP50" in out


def test_mlflow_tracking(tiny_detector, coco_dataset, tmp_path, monkeypatch):
    pytest.importorskip("mlflow")
    monkeypatch.chdir(tmp_path)  # mlflow.db and mlartifacts/ go in the working folder
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    cfg = config(tiny_detector, coco_dataset, tmp_path / "runs", tracking="mlflow",
                 settings={"epochs": 1, "batch": 3, "imgsz": 512})
    result = train(cfg, log=lambda _: None, progress=False)
    assert result.status == "finished", result.error
    assert (tmp_path / "mlflow.db").exists()

    import mlflow

    runs = mlflow.search_runs(experiment_names=["detection"])
    assert len(runs) == 1 and "metrics.test_mAP50" in runs.columns


def test_subset_trains_on_fewer_images_but_keeps_all_classes(tiny_detector, tmp_path):
    from conftest import make_coco_dataset

    data = make_coco_dataset(tmp_path / "data", counts={"train": 10, "valid": 2, "test": 2})
    cfg = config(tiny_detector, data, tmp_path / "runs", subset=2,
                 settings={"epochs": 1, "batch": 2, "imgsz": 512, "aug": "none"})
    result = train(cfg, log=lambda _: None, progress=False)
    assert result.status == "finished", result.error
    run = json.loads((result.run_dir / "run.json").read_text(encoding="utf-8"))
    assert run["subset"] == 2
    assert run["train"]["train_images"] == 2 and run["train"]["train_images_total"] == 10
    assert run["train"]["labels"] == ["cigarette", "smoking"]   # label map comes from the full split
    assert result.eval["images"] == 2                            # test split untouched
