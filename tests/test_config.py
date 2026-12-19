from pathlib import Path

import pytest

from studio.core.config import (
    ConfigError,
    dump_run_config,
    load_run_config,
    parse_run_config,
    resolve_run,
)
from studio.core.registry import default_registry_dir, load_registry

EXAMPLES = Path(__file__).resolve().parents[1] / "configs" / "examples"


@pytest.fixture(scope="module")
def reg():
    return load_registry(default_registry_dir())


def base(**overrides):
    cfg = {"task": "detection", "model": "rtdetr18", "dataset": "smoking", "data_path": "data/smoking"}
    cfg.update(overrides)
    return cfg


def resolve(reg, **overrides):
    return resolve_run(parse_run_config(base(**overrides)), reg)


def problems(reg, **overrides) -> list[str]:
    with pytest.raises(ConfigError) as exc:
        resolve(reg, **overrides)
    return exc.value.problems


# ------------------------------------------------------------------ examples
@pytest.mark.parametrize("name", ["smoking-rtdetr.yaml", "smoking-quick-test.yaml", "inline-model-and-data.yaml"])
def test_examples_are_valid(reg, name):
    run = resolve_run(load_run_config(EXAMPLES / name), reg)
    assert run.task.id == "detection" and run.license_class == "green"


# ------------------------------------------------------------------ defaults and overrides
def test_preset_defaults_filled_in(reg):
    assert resolve(reg, preset="fast").settings["epochs"] == 15
    assert resolve(reg, preset="accurate").settings["imgsz"] == 800
    run = resolve(reg)
    assert run.settings["batch"] == 8 and run.settings["fp16"] is True
    assert "frames" not in run.settings  # video-only field doesn't apply to detection


def test_overrides_win(reg):
    run = resolve(reg, settings={"epochs": 5, "imgsz": "960"})
    assert run.settings["epochs"] == 5
    assert run.settings["imgsz"] == 960  # "960" matched to the option 960


def test_defaults_when_optional_fields_omitted(reg):
    cfg = parse_run_config(base())
    assert (cfg.device, cfg.preset, cfg.compute, cfg.seed, cfg.version) == ("auto", "balanced", "local", 42, 1)


# ------------------------------------------------------------------ rejected configs
def test_unknown_setting(reg):
    assert any("no setting 'epoch'" in p for p in problems(reg, settings={"epoch": 5}))


def test_setting_out_of_range(reg):
    assert any("maximum" in p for p in problems(reg, settings={"epochs": 5000}))


def test_setting_not_an_option(reg):
    assert any("not one of" in p for p in problems(reg, settings={"imgsz": 1234}))


def test_setting_wrong_type(reg):
    assert any("true or false" in p for p in problems(reg, settings={"fp16": "yes"}))


def test_unknown_model_lists_alternatives(reg):
    p = problems(reg, model="nope")
    assert any("unknown model 'nope'" in x and "rtdetr18" in x for x in p)


def test_model_for_other_task(reg):
    assert any("is for task 'text'" in p for p in problems(reg, model="distil"))


def test_dataset_for_other_task(reg):
    assert any("'tickets' is for task 'text'" in p for p in problems(reg, dataset="tickets"))


def test_inline_dataset_wrong_format(reg):
    p = problems(reg, dataset={"path": "data/x", "format": "CSV"})
    assert any("format 'CSV'" in x for x in p)


def test_unknown_compute_and_project_mismatch(reg):
    p = problems(reg, compute="moon", project="p2")
    assert any("unknown compute 'moon'" in x for x in p)
    assert any("'p2' is a 'text' project" in x for x in p)


def test_typo_in_top_level_key():
    with pytest.raises(ConfigError) as exc:
        parse_run_config(base(epochs=10))
    assert any("epochs" in p for p in exc.value.problems)


def test_bad_device():
    with pytest.raises(ConfigError):
        parse_run_config(base(device="tpu"))


def test_unknown_task(reg):
    assert any("unknown task 'flying'" in p for p in problems(reg, task="flying"))


# ------------------------------------------------------------------ licenses
def test_non_commercial_dataset_makes_run_red(reg):
    run = resolve(reg, dataset="smokeres")
    assert run.license_class == "red" and run.needs_export_confirmation
    assert any("CC BY-NC 4.0" in w for w in run.warnings)


def test_agpl_model_makes_run_yellow(reg):
    run = resolve(reg, model="yolo26s")
    assert run.license_class == "yellow"
    assert run.plugin.id == "ultra" and "mosaic" in run.settings


def test_inline_model_without_license_is_grey(reg):
    run = resolve(reg, model={"ref": "someone/some-model", "plugin": "hf"})
    assert run.license_class == "grey" and run.needs_export_confirmation


# ------------------------------------------------------------------ other
def test_missing_data_path_is_a_warning_not_an_error(reg):
    run = resolve(reg, dataset="cctv", data_path=None)   # a registry dataset with no path of its own
    assert any("data_path" in w for w in run.warnings)


def test_registry_dataset_path_is_used_when_config_has_none(reg):
    assert resolve(reg, data_path=None).dataset.path == "data/smoking"


def test_manual_compute_warns(reg):
    assert any("run by hand" in w for w in resolve(reg, compute="colab").warnings)


def test_bake_off_models_checked(reg):
    run = resolve(reg, bake_off={"models": ["dfines", "yolo26s"]})
    assert [m.id for m in run.bake_off] == ["dfines", "yolo26s"]
    assert any("bake_off.models[0]" in p for p in problems(reg, bake_off={"models": ["distil"]}))


def test_yaml_round_trip(tmp_path):
    cfg = parse_run_config(base(model={"ref": "org/m", "plugin": "hf", "lic": "green", "license": "MIT"}))
    path = tmp_path / "run.yaml"
    path.write_text(dump_run_config(cfg), encoding="utf-8")
    again = load_run_config(path)
    assert again == cfg
    assert "lic: green" in path.read_text(encoding="utf-8")


def test_missing_file():
    with pytest.raises(ConfigError, match="not found"):
        load_run_config("nope.yaml")


# ------------------------------------------------------------------ subset
@pytest.mark.parametrize("value", [300, 1, 0.25, 0.999])
def test_subset_accepts_counts_and_fractions(reg, value):
    run = resolve(reg, subset=value)
    assert run.config.subset == value
    assert type(run.config.subset) is type(value)


@pytest.mark.parametrize("value", [0, -5, 1.5, 0.0, "half"])
def test_subset_rejects_bad_values(value):
    with pytest.raises(ConfigError, match="subset"):
        parse_run_config(base(subset=value))


def test_subset_defaults_to_everything(reg):
    assert resolve(reg).config.subset is None
