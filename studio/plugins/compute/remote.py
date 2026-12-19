"""Helpers for training somewhere else (Kaggle, Colab, later the cloud): what to send and how to read what comes back.

A remote session gets one self-contained Python script (`remote_session.py` with its parameters filled in). It
carries this code as a zip, the run config with the dataset path left as a placeholder, and where to find the data
on the remote machine. The run folder it produces has the same layout as a local one; `localize_run` points its
dataset path back at the copy on this machine so Evaluate, Try it and resume work here.
"""

from __future__ import annotations

import base64
import io
import json
import re
import zipfile
from pathlib import Path
from typing import Any

import yaml

from studio.plugins.compute import remote_session

PACKAGE_DIR = Path(__file__).resolve().parents[2]      # studio/
REPO_DIR = PACKAGE_DIR.parent
MARKER = re.compile(r"STUDIO-(PROGRESS|METRIC|NOTE|STATUS):([A-Za-z0-9+/=]+)")


def code_bundle(registry_dir: Path | None = None) -> bytes:
    """The `studio` package, the registry and pyproject.toml as a zip (no caches, tests or UI)."""
    registry_dir = Path(registry_dir) if registry_dir else REPO_DIR / "registry"
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(PACKAGE_DIR.rglob("*.py")):
            if "__pycache__" not in f.parts:
                z.write(f, f.relative_to(REPO_DIR).as_posix())
        for f in sorted(registry_dir.glob("*.json")):
            z.write(f, f"registry/{f.name}")
        z.write(REPO_DIR / "pyproject.toml", "pyproject.toml")
    return buf.getvalue()


def remote_config(config_yaml: str) -> str:
    """The run config for the remote machine: the dataset path becomes a placeholder the session fills in."""
    cfg = yaml.safe_load(config_yaml) or {}
    placeholder = remote_session.DATA_PLACEHOLDER
    if isinstance(cfg.get("dataset"), dict) and not cfg.get("data_path"):
        cfg["dataset"]["path"] = placeholder
    else:
        cfg["data_path"] = placeholder
    cfg["device"] = "auto"
    cfg["output_dir"] = "runs"
    return yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True)


def session_script(params: dict[str, Any]) -> str:
    """remote_session.py with `params` filled in. Keys: config_yaml, data_dir, work_dir, and optionally data_name,
    resume_dir + resume_name, session_hours, install, keep_checkpoints, report_every; code_zip_b64 is added."""
    params = dict(params)
    params.setdefault("code_zip_b64", base64.b64encode(code_bundle(params.pop("registry_dir", None))).decode())
    text = Path(remote_session.__file__).read_text(encoding="utf-8")
    encoded = base64.b64encode(json.dumps(params).encode("utf-8")).decode("ascii")
    assert text.count('"__STUDIO_PARAMS__"') == 1
    return text.replace('"__STUDIO_PARAMS__"', f'"{encoded}"')


def read_markers(log_text: str) -> list[tuple[str, Any]]:
    """The marker lines in a session log, in order: (kind, payload) with JSON payloads decoded."""
    out: list[tuple[str, Any]] = []
    for kind, b64 in MARKER.findall(log_text):
        try:
            text = base64.b64decode(b64).decode("utf-8")
        except (ValueError, UnicodeDecodeError):
            continue
        if kind in ("PROGRESS", "METRIC"):
            try:
                out.append((kind, json.loads(text)))
            except ValueError:
                continue
        else:
            out.append((kind, text))
    return out


def log_text_lines(log_text: str) -> list[str]:
    """The human part of a session log: marker lines left out. Kaggle returns logs as a JSON list of
    {"data": ...} entries; plain text works too."""
    text = log_text
    stripped = log_text.lstrip()
    if stripped.startswith("["):
        try:
            entries = json.loads(stripped)
            text = "".join(str(e.get("data", "")) for e in entries if isinstance(e, dict))
        except ValueError:
            pass
    return [line for line in text.splitlines() if line.strip() and not MARKER.search(line)]


class MetricsMirror:
    """Rebuilds a run's metrics.jsonl at home from METRIC markers: rows from earlier sessions stay, rows the
    current session reports (by line number) replace or extend them."""

    def __init__(self, run_dir: Path):
        self.path = Path(run_dir) / "metrics.jsonl"
        try:
            self.base = [x for x in self.path.read_text(encoding="utf-8").splitlines() if x.strip()]
        except OSError:
            self.base = []
        self.rows: dict[int, str] = {}
        self.n: int | None = None

    def add(self, payload: dict[str, Any]) -> None:
        self.rows[int(payload["i"])] = json.dumps(payload["row"])
        self.n = int(payload["n"])

    def write(self) -> None:
        if self.n is None:
            return
        lines = [self.rows.get(i, self.base[i] if i < len(self.base) else None) for i in range(self.n)]
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text("".join(f"{x}\n" for x in lines if x is not None), encoding="utf-8")


def localize_run(run_dir: Path, config_yaml: str, data_path: str) -> None:
    """After a run folder comes back: its config as written at home, and run.json's dataset path on this machine."""
    run_dir = Path(run_dir)
    (run_dir / "config.yaml").write_text(config_yaml, encoding="utf-8")
    info_path = run_dir / "run.json"
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    info.setdefault("dataset", {})["path"] = Path(data_path).as_posix()
    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")


def local_data_path(config_yaml: str, registry_dir: Path | None = None) -> str | None:
    """Where a run config's dataset is on this machine (its data_path, inline path or registry entry's path)."""
    from studio.core.config import parse_run_config, resolve_run
    from studio.core.registry import load_registry

    try:
        run = resolve_run(parse_run_config(yaml.safe_load(config_yaml)), load_registry(registry_dir))
    except Exception:
        return None
    return run.dataset.path


class RunImportError(ValueError):
    """A run archive that can't be imported."""


def import_run(archive: Path, runs_dir: Path, registry_dir: Path | None = None, name: str | None = None) -> Path:
    """Unpack a run folder zipped on another machine (the Colab notebook's run.zip) into `runs_dir`, pointing its
    dataset path at this machine's copy. Returns the new run folder."""
    archive, runs_dir = Path(archive), Path(runs_dir)
    try:
        z = zipfile.ZipFile(archive)
    except (OSError, zipfile.BadZipFile) as e:
        raise RunImportError(f"{archive.name} isn't a zip file") from e
    with z:
        names = [n for n in z.namelist() if not n.endswith("/")]
        prefix = ""
        if "run.json" not in names:  # zipped with its folder: <folder>/run.json
            tops = {n.split("/", 1)[0] for n in names}
            if len(tops) == 1 and f"{next(iter(tops))}/run.json" in names:
                prefix = next(iter(tops)) + "/"
            else:
                raise RunImportError(f"{archive.name} has no run.json: it isn't a Training Studio run folder")
        info = json.loads(z.read(prefix + "run.json"))
        base = re.sub(r"[^A-Za-z0-9_.-]+", "-", name or info.get("name") or archive.stem).strip("-") or "run"
        stamp = (info.get("started") or "").replace("-", "").replace(":", "").replace("T", "-")[:15]
        target, n = runs_dir / (f"{base}-{stamp}" if stamp else base), 1
        while target.exists():
            n += 1
            target = runs_dir / (f"{base}-{stamp}-{n}" if stamp else f"{base}-{n}")
        root = target.resolve()
        for member in names:
            rel = member[len(prefix):]
            dest = (target / rel).resolve()
            if not rel or rel.startswith(("checkpoints/", ".lock", ".stop")) or not dest.is_relative_to(root):
                continue  # skip checkpoints and anything that would land outside the run folder
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(z.read(member))
    home_cfg = target / "home-config.yaml"
    config_yaml = home_cfg.read_text(encoding="utf-8") if home_cfg.exists() else None
    if config_yaml:
        data = local_data_path(config_yaml, registry_dir)
        if data:
            localize_run(target, config_yaml, data)
    return target
