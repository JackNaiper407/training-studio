"""The Colab notebook (generated, then its training cell run here the way Colab would) and importing the run.zip
it downloads. Tiny random model, coloured squares, CPU, offline."""

import json
import os
import shutil
import subprocess
import sys

import yaml

from studio.cli import main
from studio.plugins.compute.colab import colab_notebook
from studio.plugins.compute.remote import RunImportError, import_run, read_markers

from conftest import make_folder_dataset


def config(model) -> str:
    return yaml.safe_dump({
        "version": 1, "name": "colab-test", "task": "classification",
        "model": {"ref": str(model), "plugin": "hf", "license": "Apache-2.0", "lic": "green"},
        "dataset": {"path": "data/shapes", "format": "Folder per class", "license": "CC BY 4.0", "lic": "green"},
        "compute": "colab", "preset": "fast", "tracking": "none",
        "settings": {"epochs": 2, "batch": 4, "warmup": 0, "patience": 0},
    }, sort_keys=False)


def test_notebook_trains_on_colab_and_its_run_zip_imports_here(tmp_path, tiny_vit):
    nb = colab_notebook(config(tiny_vit))
    try:
        import nbformat
        nbformat.validate(nbformat.from_dict(nb))
    except ImportError:
        pass
    sources = ["".join(c["source"]) for c in nb["cells"]]
    assert "drive.mount" in sources[1] and "MyDrive/training-studio/data/shapes" in sources[1]
    assert sources[2].startswith("%%writefile /content/studio_session.py\n")
    assert "files.download" in sources[-1] and "checkpoints" in sources[-1]

    # What Colab does with the notebook: the settings cell's folders, then the session script.
    script = tmp_path / "studio_session.py"
    script.write_text(sources[2].split("\n", 1)[1], encoding="utf-8")
    data = make_folder_dataset(tmp_path / "drive" / "data" / "shapes")
    work = tmp_path / "drive" / "runs" / "colab-test"
    env = {**os.environ, "STUDIO_DATA_DIR": str(data), "STUDIO_WORK_DIR": str(work), "STUDIO_SKIP_INSTALL": "1"}
    out = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True, encoding="utf-8",
                         timeout=600)
    assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
    assert ("STATUS", "finished") in read_markers(out.stdout)
    assert (work / "run" / "home-config.yaml").exists()

    # "Run all" again after it finished: nothing to train, no error.
    again = subprocess.run([sys.executable, str(script)], env=env, capture_output=True, text=True,
                           encoding="utf-8", timeout=600)
    assert again.returncode == 0 and "already finished" in again.stdout

    # The last cell's zip, imported at home: dataset path points at this machine's copy.
    archive = shutil.make_archive(str(tmp_path / "colab-test"), "zip", work / "run")
    home = tmp_path / "home"
    assert main(["import-run", archive, "--runs", str(home / "runs")]) == 0
    (run,) = list((home / "runs").iterdir())
    assert run.name.startswith("colab-test-")
    info = json.loads((run / "run.json").read_text(encoding="utf-8"))
    assert info["status"] == "finished" and info["dataset"]["path"] == "data/shapes"
    assert "data/shapes" in (run / "config.yaml").read_text(encoding="utf-8")
    assert (run / "model").is_dir() and (run / "eval.json").exists()

    # Importing the same zip twice gives two runs, never an overwrite.
    second = import_run(archive, home / "runs")
    assert second != run and second.exists()


def test_cli_writes_a_notebook_for_a_config_file(tmp_path, tiny_vit):
    cfg = tmp_path / "run.yaml"
    cfg.write_text(config(tiny_vit), encoding="utf-8")
    assert main(["colab", str(cfg), "-o", str(tmp_path / "nb.ipynb")]) == 0
    nb = json.loads((tmp_path / "nb.ipynb").read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4 and nb["metadata"]["accelerator"] == "GPU"


def test_import_refuses_what_isnt_a_run_and_paths_that_escape(tmp_path):
    import zipfile

    bad = tmp_path / "bad.zip"
    with zipfile.ZipFile(bad, "w") as z:
        z.writestr("notes.txt", "hello")
    try:
        import_run(bad, tmp_path / "runs")
        raise AssertionError("should refuse")
    except RunImportError as e:
        assert "no run.json" in str(e)

    sneaky = tmp_path / "sneaky.zip"
    with zipfile.ZipFile(sneaky, "w") as z:
        z.writestr("run.json", json.dumps({"name": "x", "status": "finished"}))
        z.writestr("../../escaped.txt", "nope")
        z.writestr("checkpoints/checkpoint-1/x.bin", "big")
    run = import_run(sneaky, tmp_path / "runs")
    assert (run / "run.json").exists() and not (tmp_path / "escaped.txt").exists()
    assert not (run / "checkpoints").exists()
