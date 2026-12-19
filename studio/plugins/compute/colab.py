"""Colab, the manual way (CLAUDE.md D4): the app writes a notebook, you open it in Colab and run it.

Colab's free tier doesn't allow remote control, so nothing here talks to Colab. The notebook carries this code and
the run config (the same session script Kaggle runs), keeps the run folder on your Google Drive so a disconnected
session continues where it stopped when you run it again, and ends by downloading run.zip for `studio import-run`
(or Runs > Import in the app).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import yaml

from studio.plugins.compute.remote import remote_config, session_script

DRIVE_ROOT = "/content/drive/MyDrive/training-studio"


def _cell(kind: str, source: str) -> dict:
    lines = source.strip("\n").splitlines(keepends=True)
    cell = {"cell_type": kind, "metadata": {}, "source": lines}
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    return cell


def colab_notebook(config_yaml: str, registry_dir: Path | None = None, session_hours: float = 11) -> dict:
    """A ready-to-run Colab notebook (nbformat 4) for one run config."""
    cfg = yaml.safe_load(config_yaml) or {}
    name = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(cfg.get("name") or "run")).strip("-") or "run"
    data_path = cfg.get("data_path") or (cfg["dataset"].get("path") if isinstance(cfg.get("dataset"), dict) else None)
    data_folder = Path(str(data_path)).name if data_path else name
    script = session_script({"config_yaml": remote_config(config_yaml), "data_dir": "/content/data",
                             "work_dir": f"{DRIVE_ROOT}/runs/{name}", "session_hours": session_hours,
                             "home_config_yaml": config_yaml, "registry_dir": registry_dir})
    cells = [
        _cell("markdown", f"""
# Training Studio: {name}

Made by Training Studio for one training run. To use it:

1. **Runtime > Change runtime type > T4 GPU** (or a bigger one), then **Save**.
2. Put the dataset folder (with `train/`, `valid/`, `test/` inside) on your Google Drive at
   `MyDrive/training-studio/data/{data_folder}`, or upload it as a `.zip` when the second cell asks.
3. **Runtime > Run all.** Colab asks for permission to use your Drive: the run folder is kept there, so if the
   session disconnects, **Run all** again continues from the last checkpoint.
4. The last cell downloads `{name}.zip`. In Training Studio: **Runs > Import a run**, or
   `studio import-run {name}.zip`.
"""),
        _cell("code", f"""
# Settings: change the paths if your dataset is somewhere else.
NAME = {json.dumps(name)}
DATA = {json.dumps(f"{DRIVE_ROOT}/data/{data_folder}")}
WORK = {json.dumps(f"{DRIVE_ROOT}/runs/{name}")}

import os, zipfile
from google.colab import drive
drive.mount("/content/drive")
if not os.path.isdir(DATA):
    from google.colab import files
    print(f"No dataset at {{DATA}}. Upload it as a .zip (with train/, valid/, test/ inside):")
    for fname, content in files.upload().items():
        with open("/content/" + fname, "wb") as f:
            f.write(content)
        zipfile.ZipFile("/content/" + fname).extractall("/content/data")
    DATA = "/content/data"
os.makedirs(WORK, exist_ok=True)
os.environ["STUDIO_DATA_DIR"] = DATA
os.environ["STUDIO_WORK_DIR"] = WORK
print("Dataset:", DATA, " Run folder:", WORK)
"""),
        _cell("code", "%%writefile /content/studio_session.py\n" + script),
        _cell("code", """
# Train (about 10 minutes of setup, then the training itself). Progress lines are printed as it goes.
!python /content/studio_session.py
"""),
        _cell("code", """
# Download the run (without checkpoints) to bring it back into Training Studio.
import shutil
from google.colab import files
shutil.rmtree("/content/export", ignore_errors=True)
shutil.copytree(os.path.join(WORK, "run"), "/content/export",
                ignore=shutil.ignore_patterns("checkpoints", ".lock", ".stop"))
files.download(shutil.make_archive("/content/" + NAME, "zip", "/content/export"))
"""),
    ]
    for i, cell in enumerate(cells):
        cell["id"] = f"studio-{i}"  # nbformat 4.5 wants an id on every cell
    return {"nbformat": 4, "nbformat_minor": 5, "cells": cells,
            "metadata": {"accelerator": "GPU", "colab": {"name": f"{name}.ipynb", "provenance": []},
                         "kernelspec": {"name": "python3", "display_name": "Python 3"},
                         "language_info": {"name": "python"}}}
