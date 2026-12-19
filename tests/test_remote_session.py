"""The script a remote session runs (Kaggle, Colab), run here as a separate process against folders laid out the
way those platforms mount inputs. Tiny random model, coloured squares, CPU, no internet, no pip install."""

import json
import shutil
import subprocess
import sys
import zipfile

import yaml

from studio.plugins.compute import remote_session
from studio.plugins.compute.remote import (MetricsMirror, code_bundle, localize_run, log_text_lines, read_markers,
                                           remote_config, session_script)

from conftest import make_folder_dataset


def run_config(model) -> str:
    return yaml.safe_dump({
        "version": 1, "name": "remote-test", "task": "classification",
        "model": {"ref": str(model), "plugin": "hf", "license": "Apache-2.0", "lic": "green"},
        "dataset": {"path": "data/shapes", "format": "Folder per class", "license": "CC BY 4.0", "lic": "green"},
        "compute": "local", "preset": "fast",
        "settings": {"epochs": 2, "batch": 4, "warmup": 0, "patience": 0}, "tracking": "none",
    }, sort_keys=False)


def run_session(tmp_path, name, **params):
    script = tmp_path / f"{name}.py"
    script.write_text(session_script({"install": False, "report_every": 0.2, **params}), encoding="utf-8")
    out = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, encoding="utf-8",
                         timeout=600)
    assert out.returncode == 0, out.stdout[-3000:] + out.stderr[-3000:]
    return out.stdout


def test_remote_config_leaves_the_dataset_path_to_the_session():
    inline = yaml.safe_load(remote_config("task: detection\ndataset: {path: data/x, format: COCO JSON}\n"))
    assert inline["dataset"]["path"] == remote_session.DATA_PLACEHOLDER and inline["device"] == "auto"
    by_id = yaml.safe_load(remote_config("task: detection\ndataset: smoking\ndevice: cpu\n"))
    assert by_id["data_path"] == remote_session.DATA_PLACEHOLDER and by_id["dataset"] == "smoking"


def test_code_bundle_has_the_package_registry_and_project_file_only():
    names = zipfile.ZipFile(__import__("io").BytesIO(code_bundle())).namelist()
    assert "studio/cli.py" in names and "registry/models.json" in names and "pyproject.toml" in names
    assert not [n for n in names if "__pycache__" in n or n.startswith(("tests/", "ui/"))]


def test_dataset_is_found_where_platforms_mount_it_even_as_an_archive(tmp_path):
    data = make_folder_dataset(tmp_path / "src" / "shapes", counts={"train": 1, "valid": 1, "test": 1})
    mounted = tmp_path / "input" / "datasets" / "me" / "studio-data-shapes"
    shutil.copytree(data, mounted / "shapes")
    found = remote_session.find_dir(tmp_path / "input", "studio-data-shapes")
    assert found == mounted
    assert remote_session.dataset_root(found, tmp_path / "scratch") == mounted / "shapes"

    zipped = tmp_path / "input2" / "z"
    zipped.mkdir(parents=True)
    shutil.make_archive(str(zipped / "shapes"), "zip", data)
    assert (remote_session.dataset_root(zipped, tmp_path / "scratch") / "train").is_dir()


def test_session_trains_reports_markers_and_continues_after_the_time_limit(tmp_path, tiny_vit):
    inputs = tmp_path / "kaggle" / "input"
    make_folder_dataset(inputs / "studio-data-shapes" / "shapes")
    cfg = remote_config(run_config(tiny_vit))
    common = {"config_yaml": cfg, "data_dir": str(inputs), "data_name": "studio-data-shapes"}

    # Session 1 runs out of time at once: it stops itself cleanly, keeping a checkpoint for the next session.
    work1 = tmp_path / "s1" / "working"
    log1 = run_session(tmp_path, "s1", work_dir=str(work1), session_hours=0, **common)
    kinds = [k for k, _ in read_markers(log1)]
    assert ("STATUS", "stopped") in read_markers(log1) and "NOTE" in kinds and "PROGRESS" in kinds
    assert list((work1 / "run" / "checkpoints").glob("checkpoint-*"))

    # The platform keeps session 1's output; session 2 gets it as an input and finishes the run.
    shutil.copytree(work1, inputs / "remote-test-s1")
    work2 = tmp_path / "s2" / "working"
    log2 = run_session(tmp_path, "s2", work_dir=str(work2), session_hours=11,
                       resume_dir=str(inputs), resume_name="remote-test-s1", **common)
    markers = read_markers(log2)
    assert ("STATUS", "finished") in markers
    assert any(k == "METRIC" and "eval_loss" in p["row"] for k, p in markers)
    run = work2 / "run"
    info = json.loads((run / "run.json").read_text(encoding="utf-8"))
    assert info["status"] == "finished" and len(info["resumes"]) == 1
    assert info["dataset"]["path"].endswith("studio-data-shapes/shapes")
    assert (run / "eval.json").exists() and not (run / "checkpoints").exists()  # finished: checkpoints dropped
    assert "Continuing from the previous session" in "\n".join(log_text_lines(log2))

    # Back home: metrics rebuilt from the markers match the run's own file; the dataset path points here.
    home = tmp_path / "home-run"
    home.mkdir()
    mirror = MetricsMirror(home)
    for kind, payload in markers:
        if kind == "METRIC":
            mirror.add(payload)
    mirror.write()
    remote_rows = [json.loads(x) for x in (run / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if x]
    home_rows = [json.loads(x) for x in (home / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if x]
    assert home_rows == remote_rows
    shutil.copytree(run, home, dirs_exist_ok=True)
    localize_run(home, run_config(tiny_vit), "data/shapes")
    assert json.loads((home / "run.json").read_text(encoding="utf-8"))["dataset"]["path"] == "data/shapes"
    assert "data/shapes" in (home / "config.yaml").read_text(encoding="utf-8")


def test_kaggle_style_json_logs_are_read_too():
    text = json.dumps([{"stream_name": "stdout", "time": 1.0, "data": "hello\n"},
                       {"stream_name": "stdout", "time": 2.0, "data": "STUDIO-STATUS:ZmluaXNoZWQ=\n"}])
    assert read_markers(text) == [("STATUS", "finished")]
    assert log_text_lines(text) == ["hello"]
