"""Image classification (build plan Step 6): the folder-per-class reader, training with the HF and timm plug-ins,
scoring, prediction and ONNX export. Tiny random models and coloured squares, all on CPU and offline."""

import json

import numpy as np
import pytest

from studio.cli import main
from studio.core.config import parse_run_config
from studio.data import DataError, detect_format, summarize
from studio.data.folders import load_split, take_subset
from studio.inference.models import export_model, load_model, predict
from studio.plugins.frameworks.hf.classification import scores
from studio.runner.train import train

from conftest import SHAPES, make_folder_dataset

CLASSES = sorted(SHAPES)


def config(model, data, out, plugin="hf", **settings):
    return parse_run_config({
        "version": 1, "task": "classification",
        "model": {"ref": str(model), "plugin": plugin, "license": "Apache-2.0", "lic": "green"},
        "dataset": {"path": str(data), "format": "Folder per class", "license": "CC BY 4.0", "lic": "green"},
        "device": "cpu", "preset": "fast",
        "settings": {"epochs": 2, "batch": 4, "warmup": 0, "patience": 0, **settings},
        "output_dir": str(out), "tracking": "none",
    })


@pytest.fixture(scope="module")
def trained_vit(tmp_path_factory, tiny_vit):
    root = tmp_path_factory.mktemp("cls")
    data = make_folder_dataset(root / "data")
    result = train(config(tiny_vit, data, root / "runs"), log=lambda _: None, progress=False)
    assert result.status == "finished", result.error
    return result.run_dir, data


# ---------------------------------------------------------------- reader
def test_folder_reader_summary_and_format(tmp_path):
    data = make_folder_dataset(tmp_path / "d", counts={"train": 3, "val": 1, "test": 1})
    assert detect_format(data) == "Folder per class"
    s = summarize(data)
    assert s.format == "Folder per class"
    assert s.classes == {c: 3 for c in CLASSES}
    assert s.splits["valid"]["images"] == 3  # "val/" is accepted as the validation split
    assert any("500" in w for w in s.warnings)


def test_folder_reader_problems(tmp_path):
    (tmp_path / "train" / "only").mkdir(parents=True)
    from PIL import Image

    Image.new("RGB", (8, 8)).save(tmp_path / "train" / "only" / "a.jpg")
    with pytest.raises(DataError) as e:
        summarize(tmp_path, "Folder per class")
    assert any("class" in p for p in e.value.problems)


def test_subset_is_seeded_and_keeps_classes_from_the_full_split(tmp_path):
    data = make_folder_dataset(tmp_path / "d", counts={"train": 10, "valid": 1, "test": 1})
    split = load_split(data, "train")
    a, b = take_subset(split, 6, 42), take_subset(split, 6, 42)
    assert len(a.items) == 6 and a.items == b.items
    assert split.classes == CLASSES


def test_scores_known_values():
    r = scores([0, 0, 1, 1, 2], [0, 1, 1, 1, 0], ["a", "b", "c"])
    m = r["metrics"]
    assert m["Accuracy"] == 0.6
    assert r["per_class"]["b"] == {"Precision": round(2 / 3, 4), "Recall": 1.0, "F1": 0.8, "images": 2}
    assert r["per_class"]["c"]["Recall"] == 0.0
    assert r["matrix"] == [[1, 1, 0], [0, 2, 0], [1, 0, 0]]


# ---------------------------------------------------------------- training
def test_train_vit_end_to_end(trained_vit):
    run_dir, _ = trained_vit
    run = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    assert run["status"] == "finished" and run["task"] == "classification"
    assert run["dataset"]["format"] == "Folder per class"
    assert run["train"]["labels"] == CLASSES
    assert run["settings"]["imgsz"] == 224 and run["settings"]["smoothing"] == 0.1

    ev = json.loads((run_dir / "eval.json").read_text(encoding="utf-8"))
    assert set(ev["metrics"]) == {"Accuracy", "F1 (macro)", "Precision", "Recall"}  # = registry task metrics
    assert ev["images"] == 6 and set(ev["per_class"]) == set(CLASSES)

    pre = json.loads((run_dir / "model" / "studio-preprocess.json").read_text(encoding="utf-8"))
    assert pre["image_size"] == [224, 224] and pre["interpolate_pos_encoding"] is True

    an = json.loads((run_dir / "analysis.json").read_text(encoding="utf-8"))
    assert an["task"] == "classification" and an["labels"] == CLASSES
    assert an["totals"]["images"] == 6 and sum(map(sum, an["matrix"]["counts"])) == 6
    wrong = [i["correct"] for i in an["images"]]
    assert wrong == sorted(wrong)  # mistakes first


def test_train_timm_frozen_backbone(tiny_timm, folder_dataset, tmp_path):
    lines = []
    result = train(config(tiny_timm, folder_dataset, tmp_path / "runs", plugin="timm", imgsz=224, freeze=True,
                          aug="heavy"), log=lines.append, progress=False)
    assert result.status == "finished", result.error
    assert any("Backbone frozen" in line for line in lines)
    model_cfg = json.loads((result.run_dir / "model" / "config.json").read_text(encoding="utf-8"))
    assert model_cfg["label_names"] == CLASSES  # not the checkpoint's old names
    assert load_model(result.run_dir, "cpu").predictor.labels == CLASSES


def test_timm_plugin_refuses_detection(tiny_timm, coco_dataset, tmp_path):
    from studio.core.config import ConfigError, resolve_run
    from studio.core.registry import load_registry

    # The registry lists timm as classification-only, so a detection run with it doesn't resolve.
    cfg = parse_run_config({
        "version": 1, "task": "detection",
        "model": {"ref": str(tiny_timm), "plugin": "timm", "license": "Apache-2.0", "lic": "green"},
        "dataset": {"path": str(coco_dataset), "format": "COCO JSON", "license": "CC BY 4.0", "lic": "green"},
        "device": "cpu", "output_dir": str(tmp_path), "tracking": "none",
    })
    with pytest.raises(ConfigError) as e:
        resolve_run(cfg, load_registry())
    assert any("'timm' can't train task 'detection'" in p for p in e.value.problems)


# ---------------------------------------------------------------- predict / evaluate / export
def test_predict_images_and_refuse_video(trained_vit, tmp_path):
    run_dir, data = trained_vit
    model = load_model(run_dir, "cpu")
    assert model.task == "classification" and model.predictor.labels == CLASSES
    what, out, summary = predict(model, data / "test", tmp_path / "out")
    assert what == "classes" and len(summary["images"]) == 6
    first = summary["images"][0]
    assert first["label"] in CLASSES and len(first["top"]) == 3
    assert abs(sum(g["score"] for g in first["top"]) - 1) < 1e-3
    assert (out / "classifications.json").is_file()

    video = tmp_path / "clip.mp4"
    video.write_bytes(b"not really a video")
    with pytest.raises(ValueError, match="video"):
        predict(model, video, tmp_path / "out2")


def test_cli_evaluate_classification(trained_vit, capsys):
    run_dir, _ = trained_vit
    (run_dir / "analysis.json").unlink()
    assert main(["evaluate", str(run_dir), "--device", "cpu"]) == 0
    assert "wrong" in capsys.readouterr().out
    an = json.loads((run_dir / "analysis.json").read_text(encoding="utf-8"))
    assert an["task"] == "classification" and an["totals"]["images"] == 6


def test_onnx_export_matches_pytorch(trained_vit, tmp_path):
    from PIL import Image

    run_dir, data = trained_vit
    out, meta = export_model(run_dir, "onnx", tmp_path / "bundle", log=lambda _: None)
    assert meta["task"] == "classification" and meta["labels"] == CLASSES
    assert meta["max_difference_vs_pytorch"] < 1e-3
    readme = (out / "README.txt").read_text(encoding="utf-8")
    assert "softmax" in readme and "onnx_classifier.py" in readme and "pred_boxes" not in readme

    onnx_model = load_model(out)
    assert onnx_model.kind == "onnx" and onnx_model.task == "classification"
    imgs = [np.array(Image.open(p).convert("RGB")) for p in sorted((data / "test").rglob("*.jpg"))]
    torch_top = load_model(run_dir, "cpu").predictor.classify(imgs, top_k=3)
    onnx_top = onnx_model.predictor.classify(imgs, top_k=3)
    for t, o in zip(torch_top, onnx_top):
        # Same recipe (resize, scale, normalize); PIL vs torchvision resizing differs by rounding only.
        assert np.allclose([g.score for g in t], [g.score for g in o], atol=0.02)
