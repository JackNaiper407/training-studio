"""The script one remote training session runs (a Kaggle notebook session or a Colab notebook).

It is sent as text with its parameters filled in (`PARAMS_B64`), so it imports nothing from `studio` at the top: it
first unpacks the code bundle it carries, installs what the remote machine lacks, then runs the usual
`studio train` there. While training it prints marker lines that the machine at home reads from the session log:

    STUDIO-PROGRESS:<base64 JSON>   the run's progress.json
    STUDIO-METRIC:<base64 JSON>     {"i": line number, "n": lines in metrics.jsonl, "row": that line}
    STUDIO-NOTE:<base64 text>       something worth showing on the run page
    STUDIO-STATUS:<base64 text>     the run's status when the session ends (finished | stopped | failed)

Base64 keeps the payloads intact however the log is wrapped or escaped on its way back.

A session that runs out of time stops itself cleanly (the same `.stop` request as the Stop button) a little before
the platform would end it, so its checkpoint is complete and the next session resumes from it.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import threading
import time
import zipfile
from pathlib import Path

PARAMS_B64 = "__STUDIO_PARAMS__"
DATA_PLACEHOLDER = "@STUDIO_DATA@"
KEEP_GPU_BUILDS = ("torch", "torchvision", "torchaudio")  # the platform's CUDA builds; don't replace them


def say(kind: str, payload) -> None:
    text = payload if isinstance(payload, str) else json.dumps(payload, separators=(",", ":"))
    print(f"STUDIO-{kind}:{base64.b64encode(text.encode('utf-8')).decode('ascii')}", flush=True)


def find_dir(root: Path, name: str, depth: int = 4) -> Path | None:
    """A folder called `name` at or under `root` (platforms mount inputs at slightly different depths)."""
    if not root.is_dir():
        return None
    level = [root]
    for _ in range(depth + 1):
        nxt = []
        for d in level:
            if d.name == name:
                return d
            try:
                nxt += [c for c in sorted(d.iterdir()) if c.is_dir()]
            except OSError:
                pass
        level = nxt
    return None


def dataset_root(folder: Path, scratch: Path) -> Path:
    """The folder that holds the splits (train/ and friends). Archives are unpacked into `scratch` first."""
    def holder(base: Path) -> Path | None:
        for d in [base, *sorted(p for p in base.rglob("*") if p.is_dir())]:
            if (d / "train").is_dir():
                return d
        return None

    found = holder(folder)
    if found:
        return found
    archives = [p for p in folder.rglob("*") if p.suffix.lower() in (".zip", ".tar") or p.name.endswith(".tar.gz")]
    if archives:
        scratch.mkdir(parents=True, exist_ok=True)
        for a in archives:
            if a.suffix.lower() == ".zip":
                with zipfile.ZipFile(a) as z:
                    z.extractall(scratch)
            else:
                with tarfile.open(a) as t:
                    t.extractall(scratch, filter="data")
        found = holder(scratch)
        if found:
            return found
    raise SystemExit(f"No dataset with a train/ folder found in {folder}")


def install(code: Path) -> None:
    """pip-install the project's dependencies, except PyTorch (the platform's GPU build stays)."""
    import tomllib

    deps = tomllib.loads((code / "pyproject.toml").read_text(encoding="utf-8"))["project"]["dependencies"]
    keep = [d for d in deps if re.split(r"[<>=!~;\[ ]", d, maxsplit=1)[0].lower() not in KEEP_GPU_BUILDS]
    print("Installing:", ", ".join(keep), flush=True)
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *keep], check=True)


class Reporter(threading.Thread):
    """Prints progress and metric markers, and asks the run to stop when the session's time is nearly up."""

    def __init__(self, run_dir: Path, deadline: float, every: float):
        super().__init__(daemon=True)
        self.run_dir, self.deadline, self.every = run_dir, deadline, every
        self.sent_progress = None
        self.sent_rows: dict[int, str] = {}
        self.sent_n = -1
        self.asked_stop = False
        self.done = threading.Event()

    def report(self) -> None:
        try:
            prog = (self.run_dir / "progress.json").read_text(encoding="utf-8")
        except OSError:
            prog = None
        if prog and prog != self.sent_progress:
            try:
                say("PROGRESS", json.loads(prog))
                self.sent_progress = prog
            except ValueError:
                pass  # caught mid-write; next time
        try:
            lines = [x for x in (self.run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        except OSError:
            lines = []
        complete = lines[:-1] if lines and not lines[-1].endswith("}") else lines  # the last may be mid-write
        n = len(complete)
        changed = [i for i, line in enumerate(complete) if self.sent_rows.get(i) != line]
        if not changed and n != self.sent_n and n:
            changed = [n - 1]  # rows were cut (a resume trims rows past its checkpoint): say the new length
        for i in changed:
            try:
                say("METRIC", {"i": i, "n": n, "row": json.loads(complete[i])})
            except ValueError:
                continue
        self.sent_rows = dict(enumerate(complete))
        self.sent_n = n

    def check_deadline(self) -> None:
        if not self.asked_stop and time.time() >= self.deadline:
            self.asked_stop = True
            self.run_dir.mkdir(parents=True, exist_ok=True)
            (self.run_dir / ".stop").write_text("session time limit", encoding="utf-8")
            say("NOTE", "This session's time is nearly up: saving a checkpoint; the next session continues from it.")

    def run(self) -> None:
        while not self.done.wait(self.every):
            self.check_deadline()
            self.report()


def main() -> int:
    p = json.loads(base64.b64decode(PARAMS_B64).decode("utf-8"))
    for key in ("data_dir", "work_dir"):  # a notebook's own settings cell may set these (Colab)
        p[key] = os.environ.get(f"STUDIO_{key.upper()}", p[key])
    started = time.time()
    work = Path(p["work_dir"])
    work.mkdir(parents=True, exist_ok=True)
    code = work / "studio-code"
    shutil.rmtree(code, ignore_errors=True)
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(p["code_zip_b64"]))) as z:
        z.extractall(code)
    if p.get("install", True) and not os.environ.get("STUDIO_SKIP_INSTALL"):
        install(code)

    data_in = Path(p["data_dir"])
    if p.get("data_name"):
        data_in = find_dir(data_in, p["data_name"]) or data_in
    data = dataset_root(data_in, work / "data")
    print(f"Dataset: {data}", flush=True)

    run = work / "run"
    if p.get("resume_name") and not (run / "config.yaml").exists():
        prev = find_dir(Path(p["resume_dir"]), p["resume_name"])
        prev_run = prev / "run" if prev and (prev / "run").is_dir() else None
        if prev_run is None:
            raise SystemExit(f"The previous session's run folder wasn't found under {p['resume_dir']}")
        shutil.copytree(prev_run, run, ignore=shutil.ignore_patterns(".lock"))
        print(f"Continuing from the previous session: {prev_run}", flush=True)

    registry = code / "registry"
    try:
        already = json.loads((run / "run.json").read_text(encoding="utf-8")).get("status") == "finished"
    except (OSError, ValueError):
        already = False
    if already:  # e.g. "Run all" again in a notebook after the run finished
        print("This run has already finished; nothing to train.", flush=True)
        say("STATUS", "finished")
        return 0
    if (run / "config.yaml").exists():   # a stopped run: carry on from its last checkpoint
        command = ["train", "--resume", str(run)]
    else:
        cfg = work / "config.yaml"
        cfg.write_text(p["config_yaml"].replace(DATA_PLACEHOLDER, data.as_posix()), encoding="utf-8")
        command = ["train", str(cfg), "--run-dir", str(run)]

    env = {**os.environ, "PYTHONPATH": str(code), "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
    reporter = Reporter(run, started + float(p.get("session_hours", 11)) * 3600, float(p.get("report_every", 20)))
    reporter.start()
    proc = subprocess.run([sys.executable, "-m", "studio.cli", *command, "--registry", str(registry),
                           "--no-progress"], env=env, cwd=work)
    reporter.done.set()
    reporter.join(timeout=5)
    reporter.report()

    try:
        status = json.loads((run / "run.json").read_text(encoding="utf-8")).get("status") or "failed"
    except (OSError, ValueError):
        status = "failed"
    if p.get("home_config_yaml") and run.is_dir():  # the config as written at home, for `studio import-run`
        (run / "home-config.yaml").write_text(p["home_config_yaml"], encoding="utf-8")
    if status == "finished" and not p.get("keep_checkpoints"):
        shutil.rmtree(run / "checkpoints", ignore_errors=True)  # the model is saved; keeps the download small
    say("STATUS", status)
    print(f"studio exited with code {proc.returncode}; run status: {status}", flush=True)
    return 0  # the run's own status says how it went; a non-zero exit would hide the outputs on some platforms


if __name__ == "__main__":
    sys.exit(main())
