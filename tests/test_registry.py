import json
import shutil
from pathlib import Path

import pytest

from studio.core.registry import RegistryError, default_registry_dir, load_registry

REGISTRY = default_registry_dir()


@pytest.fixture
def reg_dir(tmp_path: Path) -> Path:
    """A writable copy of the shipped registry, to break on purpose."""
    dest = tmp_path / "registry"
    shutil.copytree(REGISTRY, dest)
    return dest


def edit(reg_dir: Path, name: str, change) -> None:
    path = reg_dir / f"{name}.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    result = change(data)
    path.write_text(json.dumps(data if result is None else result), encoding="utf-8")


def problems_for(reg_dir: Path) -> list[str]:
    with pytest.raises(RegistryError) as exc:
        load_registry(reg_dir)
    return exc.value.problems


def entry(items: list[dict], id: str) -> dict:
    return next(x for x in items if x["id"] == id)


# ------------------------------------------------------------------ shipped registry
def test_shipped_registry_loads():
    reg = load_registry(REGISTRY)
    assert (len(reg.tasks), len(reg.plugins), len(reg.models)) == (8, 8, 23)
    assert (len(reg.adapters), len(reg.compute), len(reg.datasets), len(reg.projects)) == (6, 5, 5, 3)  # adapters: + "local" (This machine, Step 4)
    assert len(reg.gpus) == 13


def test_lookups_and_readable_names():
    reg = load_registry(REGISTRY)
    m = reg.model("rtdetr18")
    assert m.ref == "PekingU/rtdetr_v2_r18vd" and m.license_class == "green" and m.pretrained_on == "COCO"
    assert reg.model("nope") is None
    assert {x.id for x in reg.models_for("detection")} >= {"rtdetr18", "dfines", "yolo26s"}


def test_plugin_fields_and_preset_defaults():
    hf = load_registry(REGISTRY).plugin("hf")
    det = {f.key for f in hf.fields_for("detection")}
    assert "imgsz" in det and "frames" not in det and "maxlen" not in det
    assert hf.defaults("detection", "fast")["epochs"] == 15
    assert hf.defaults("detection", "accurate")["imgsz"] == 800
    assert hf.defaults("detection")["batch"] == 8  # no preset values -> default


def test_round_trip_keeps_short_keys(reg_dir: Path):
    files = load_registry(REGISTRY).to_json_files()
    assert files["models"][0]["lic"] == "green"
    assert files["plugins"][0]["settings"][0]["k"] == "epochs"
    for name, data in files.items():
        (reg_dir / f"{name}.json").write_text(json.dumps(data), encoding="utf-8")
    assert load_registry(reg_dir).to_json_files() == files


# ------------------------------------------------------------------ broken entries
def test_model_with_unknown_task_and_plugin(reg_dir: Path):
    edit(reg_dir, "models", lambda d: entry(d, "rtdetr18").update(task="flying", plugin="nope"))
    p = problems_for(reg_dir)
    assert any("unknown task 'flying'" in x for x in p)
    assert any("unknown plug-in 'nope'" in x for x in p)


def test_model_plugin_cant_train_its_task(reg_dir: Path):
    edit(reg_dir, "models", lambda d: entry(d, "rtdetr18").update(plugin="timm"))
    assert any("can't train task 'detection'" in x for x in problems_for(reg_dir))


def test_bad_license_class(reg_dir: Path):
    edit(reg_dir, "models", lambda d: entry(d, "rtdetr18").update(lic="blue"))
    assert any("rtdetr18" in x and "lic" in x for x in problems_for(reg_dir))


def test_duplicate_id(reg_dir: Path):
    edit(reg_dir, "models", lambda d: d.append(dict(entry(d, "rtdetr18"))))
    assert any("duplicate id 'rtdetr18'" in x for x in problems_for(reg_dir))


def test_typo_in_field_name_is_caught(reg_dir: Path):
    edit(reg_dir, "models", lambda d: entry(d, "rtdetr18").update(licence="MIT"))
    assert any("licence" in x for x in problems_for(reg_dir))


def test_task_with_unknown_kind(reg_dir: Path):
    edit(reg_dir, "tasks", lambda d: entry(d, "detection").update(kind="hologram"))
    assert any("detection" in x and "kind" in x for x in problems_for(reg_dir))


def test_plugin_with_unknown_task(reg_dir: Path):
    edit(reg_dir, "plugins", lambda d: entry(d, "mmdet")["tasks"].append("keypoints"))
    assert any("plugins[mmdet]: unknown task 'keypoints'" in x for x in problems_for(reg_dir))


def test_select_default_not_in_options(reg_dir: Path):
    def change(d):
        imgsz = next(s for s in entry(d, "hf")["settings"] if s["k"] == "imgsz")
        imgsz["d"] = 999
    edit(reg_dir, "plugins", change)
    assert any("imgsz" in x and "999" in x for x in problems_for(reg_dir))


def test_number_preset_out_of_range(reg_dir: Path):
    def change(d):
        epochs = next(s for s in entry(d, "hf")["settings"] if s["k"] == "epochs")
        epochs["p"]["accurate"] = 9999
    edit(reg_dir, "plugins", change)
    assert any("epochs" in x and "maximum" in x for x in problems_for(reg_dir))


def test_setting_limited_to_task_plugin_doesnt_support(reg_dir: Path):
    def change(d):
        entry(d, "timm")["settings"][0]["tasks"] = ["detection"]
    edit(reg_dir, "plugins", change)
    assert any("doesn't support" in x for x in problems_for(reg_dir))


def test_same_setting_twice_for_same_task(reg_dir: Path):
    def change(d):
        s = entry(d, "timm")["settings"]
        s.append(dict(s[0]))
    edit(reg_dir, "plugins", change)
    assert any("defined twice" in x for x in problems_for(reg_dir))


def test_compute_with_unknown_adapter(reg_dir: Path):
    edit(reg_dir, "compute", lambda d: entry(d, "kaggle").update(adapter="slurm"))
    assert any("unknown adapter 'slurm'" in x for x in problems_for(reg_dir))


def test_dataset_split_must_add_to_100(reg_dir: Path):
    edit(reg_dir, "datasets", lambda d: entry(d, "smoking").update(split=[70, 20, 20]))
    assert any("adding up to 100" in x for x in problems_for(reg_dir))


def test_dataset_format_must_belong_to_task(reg_dir: Path):
    edit(reg_dir, "datasets", lambda d: entry(d, "smoking").update(format="Chat JSONL"))
    assert any("format 'Chat JSONL'" in x for x in problems_for(reg_dir))


def test_dataset_alert_classes_must_be_its_classes(reg_dir: Path):
    edit(reg_dir, "datasets", lambda d: entry(d, "smoking").update(alert_classes=["smoking", "vaping"]))
    assert any("alert_classes ['vaping']" in x for x in problems_for(reg_dir))


def test_project_dataset_task_mismatch(reg_dir: Path):
    edit(reg_dir, "projects", lambda d: entry(d, "p1").update(dataset="tickets"))
    assert any("projects[p1]" in x and "tickets" in x for x in problems_for(reg_dir))


def test_invalid_json_reported(reg_dir: Path):
    (reg_dir / "tasks.json").write_text("[{ not json", encoding="utf-8")
    assert any("tasks.json: not valid JSON" in x for x in problems_for(reg_dir))


def test_every_problem_reported_not_just_first(reg_dir: Path):
    edit(reg_dir, "models", lambda d: entry(d, "rtdetr18").update(lic="blue"))
    edit(reg_dir, "compute", lambda d: entry(d, "kaggle").update(adapter="slurm"))
    assert len(problems_for(reg_dir)) >= 2


def test_missing_folder():
    with pytest.raises(RegistryError, match="not found"):
        load_registry("does/not/exist")


# ------------------------------------------------------------------ "Validate and add"
def test_add_valid_model():
    reg = load_registry(REGISTRY)
    new = reg.with_entry("model", {"id": "my-det", "name": "My detector", "ref": "org/my-det",
                                   "task": "detection", "plugin": "hf", "lic": "green", "license": "MIT"})
    assert new.model("my-det") is not None
    assert reg.model("my-det") is None  # original unchanged


def test_add_rejects_bad_references():
    reg = load_registry(REGISTRY)
    with pytest.raises(RegistryError) as exc:
        reg.with_entry("model", {"id": "x", "name": "X", "ref": "x", "task": "keypoints",
                                 "plugin": "hf", "lic": "green", "license": "MIT"})
    assert any("unknown task 'keypoints'" in p for p in exc.value.problems)


def test_add_task_then_plugin_using_it():
    reg = load_registry(REGISTRY)
    reg = reg.with_entry("task", {"id": "keypoints", "name": "Pose / keypoints",
                                  "formats": ["COCO keypoints"], "metrics": ["OKS mAP"], "kind": "vision"})
    reg = reg.with_entry("plugin", {"id": "detectron", "name": "Detectron2", "license": "Apache-2.0",
                                    "tasks": ["detection", "keypoints"],
                                    "settings": [{"k": "epochs", "l": "Epochs", "t": "number", "d": 30}]})
    assert reg.plugin("detectron").defaults("keypoints") == {"epochs": 30}


def test_add_unknown_kind():
    with pytest.raises(RegistryError, match="unknown entry type"):
        load_registry(REGISTRY).with_entry("widget", {})
