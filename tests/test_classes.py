"""Training only some of a dataset's classes (`classes` in a run config), e.g. smoking + cigarette without
not_smoking. The other classes' boxes are left out; their images stay, with nothing to find."""

import json

import pytest

from studio.core.config import ConfigError, parse_run_config, resolve_run
from studio.core.registry import load_registry
from studio.data.coco import DataError, build_label_map, keep_classes, load_split
from tests.test_train import config


def test_keep_classes_drops_other_boxes_but_keeps_their_images(coco_dataset):
    train = load_split(coco_dataset, "train")
    only = keep_classes(train, ["cigarette"])
    assert len(only.images) == len(train.images)                      # no image is thrown away
    names = {c["id"]: c["name"] for c in only.categories}
    assert {names[a["category_id"]] for anns in only.annotations.values() for a in anns} == {"cigarette"}
    assert build_label_map(only).names == ["cigarette"]
    assert keep_classes(train, None) is train
    with pytest.raises(DataError, match="no boxes"):
        keep_classes(train, ["not_smoking"])


def test_config_checks_the_classes_and_narrows_the_alert_classes():
    reg = load_registry()
    base = {"task": "detection", "model": "rtdetr18", "dataset": "smoking"}
    run = resolve_run(parse_run_config({**base, "classes": ["cigarette", "smoking"]}), reg)
    assert run.config.classes == ["cigarette", "smoking"] and run.dataset.alert_classes == ["cigarette", "smoking"]
    run = resolve_run(parse_run_config({**base, "classes": ["smoking", "not_smoking"]}), reg)
    assert run.dataset.alert_classes == ["smoking"]                    # cigarette isn't trained, so can't alert
    with pytest.raises(ConfigError, match="aren't classes of the dataset"):
        resolve_run(parse_run_config({**base, "classes": ["smokin"]}), reg)
    with pytest.raises(ConfigError, match="listed twice"):
        resolve_run(parse_run_config({**base, "classes": ["smoking", "smoking"]}), reg)
    with pytest.raises(ConfigError):
        parse_run_config({**base, "classes": []})


def test_training_only_one_class_end_to_end(tiny_detector, coco_dataset, tmp_path):
    from studio.runner.train import train

    result = train(config(tiny_detector, coco_dataset, tmp_path / "runs", classes=["cigarette"],
                          settings={"epochs": 1, "batch": 3, "imgsz": 512, "warmup": 0, "patience": 0}),
                   log=lambda _: None, progress=False)
    info = json.loads((result.run_dir / "run.json").read_text())
    assert info["status"] == "finished" and info["classes"] == ["cigarette"]
    model_cfg = json.loads((result.run_dir / "model" / "config.json").read_text())
    assert list(model_cfg["id2label"].values()) == ["cigarette"]      # the model only knows the chosen class
    scores = json.loads((result.run_dir / "eval.json").read_text())
    assert set(scores["per_class"]) == {"cigarette"}                  # test scoring ignores the other class
