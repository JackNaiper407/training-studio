"""Train on Kaggle's free GPUs: upload the dataset once (private), run each session as a private Kaggle notebook,
follow it through its log, bring the run folder back, and continue in a new session when one runs out of time.

Sign-in is the Kaggle CLI's own business (`uv run kaggle auth login`, or its token file / KAGGLE_API_TOKEN); this
module never reads or prints credentials. The optional extra `kaggle` installs the CLI (`uv sync --extra kaggle`).

How a Kaggle run goes (state in the run folder's kaggle.json, so a later Resume can find it):
1. The dataset folder is uploaded as a private Kaggle dataset named after its contents, so the same data is
   uploaded once and reused by later runs.
2. Session n is a private notebook `<user>/studio-<run>-s<n>` running `remote_session.py` on a GPU. Session n > 1
   gets session n-1's output (its run folder with checkpoints) as an input and resumes from it.
3. While it runs, its log is read every minute: progress, loss and log lines appear on the run page as usual.
4. When it ends, the run folder comes back (without checkpoints once finished). A session that stopped at its time
   limit is followed by the next one, up to `max_sessions`.

Kaggle has no way to stop a running session from outside. Stop therefore means "no further sessions"; the current
one runs to its end. Force stop deletes the notebook, which ends the session at once but loses its output.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from studio.plugins.compute.base import ComputeAdapter, Job
from studio.plugins.compute.remote import (MetricsMirror, localize_run, log_text_lines, read_markers, remote_config,
                                           session_script)

STATE_FILE = "kaggle.json"
# The GPU names the registry offers -> Kaggle's machine shapes (`kaggle kernels push --accelerator`).
ACCELERATORS = {"T4": "NvidiaTeslaT4", "L4": "NvidiaL4", "P100": "NvidiaTeslaP100"}
# Dataset licences as the registry writes them -> Kaggle's licence names.
LICENSES = {"cc by 4.0": "CC-BY-4.0", "cc-by-4.0": "CC-BY-4.0", "cc0": "CC0-1.0", "cc0 1.0": "CC0-1.0",
            "public domain": "CC0-1.0", "cc by-sa 4.0": "CC-BY-SA-4.0", "mit": "other", "apache-2.0": "other"}
STOPPED_EXIT = 3          # as `studio train`: stopped, can be resumed
KILLED_EXIT = 137
SIGN_IN_HELP = ("Not signed in to Kaggle. In a terminal in the project folder run:  uv run kaggle auth login  "
                "(it opens kaggle.com in your browser). Kaggle also needs a verified phone number for GPUs.")


class KaggleError(RuntimeError):
    pass


class KaggleCli:
    """The `kaggle` command, run as `python -m kaggle` with this Python. Every call can raise KaggleError."""

    def __init__(self, timeout: float = 1800):
        self.timeout = timeout

    def _run(self, *args: str, timeout: float | None = None) -> str:
        try:
            out = subprocess.run([sys.executable, "-m", "kaggle", *args], capture_output=True, text=True,
                                 encoding="utf-8", errors="replace", timeout=timeout or self.timeout,
                                 stdin=subprocess.DEVNULL,
                                 # no console window flashing up each minute when the backend has none (desktop app)
                                 creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except subprocess.TimeoutExpired as e:
            raise KaggleError(f"kaggle {args[0]} {args[1] if len(args) > 1 else ''} took too long") from e
        text = (out.stdout or "") + (out.stderr or "")
        if out.returncode != 0 or "Authentication required" in text:
            lines = [x for x in text.strip().splitlines() if x.strip()]
            if "Authentication required" in text:
                raise KaggleError(SIGN_IN_HELP)
            raise KaggleError(" ".join(lines[-3:]) or f"kaggle {' '.join(args[:2])} failed ({out.returncode})")
        return text

    def username(self) -> str:
        text = self._run("config", "view", timeout=60)
        m = re.search(r"username:\s*(\S+)", text)
        if not m or m.group(1).lower() in ("none", "null"):
            raise KaggleError(SIGN_IN_HELP)
        return m.group(1)

    def dataset_status(self, ref: str) -> str | None:
        """'ready', 'pending', ... or None when there's no such dataset."""
        try:
            return self._run("datasets", "status", ref, timeout=120).strip().splitlines()[-1].strip().lower()
        except KaggleError as e:
            if re.search(r"404|not found|does not exist", str(e), re.I):
                return None
            raise

    def dataset_create(self, folder: Path) -> None:
        self._run("datasets", "create", "-p", str(folder), "-r", "tar", "-q")

    def kernel_push(self, folder: Path, accelerator: str | None) -> None:
        self._run("kernels", "push", "-p", str(folder), *(["--accelerator", accelerator] if accelerator else []))

    def kernel_status(self, ref: str) -> str:
        """queued | running | complete | error | cancelled (Kaggle's wording varies between CLI versions)."""
        text = self._run("kernels", "status", ref, timeout=120).lower()
        for word, status in (("cancel", "cancelled"), ("error", "error"), ("complete", "complete"),
                             ("running", "running"), ("queued", "queued"), ("new", "queued")):
            if word in text.rsplit("status", 1)[-1]:
                return status
        return "running"

    def kernel_logs(self, ref: str) -> str:
        return self._run("kernels", "logs", ref, timeout=300)

    def kernel_output(self, ref: str, dest: Path, pattern: str | None = None) -> None:
        self._run("kernels", "output", ref, "-p", str(dest), "-o", "-q",
                  *(["--file-pattern", pattern] if pattern else []), timeout=3600)

    def kernel_delete(self, ref: str) -> None:
        self._run("kernels", "delete", ref, "-y", timeout=120)


_sign_in: dict[str, Any] = {"at": 0.0, "user": None, "problem": None}


def _signed_in_user(cli: KaggleCli, max_age: float = 60) -> str:
    """The Kaggle username, checked at most once a minute (the Compute screen asks often). Raises KaggleError."""
    if time.time() - _sign_in["at"] > max_age:
        try:
            _sign_in.update(user=cli.username(), problem=None)
        except KaggleError as e:
            _sign_in.update(user=None, problem=str(e))
        _sign_in["at"] = time.time()
    if _sign_in["user"] is None:
        raise KaggleError(_sign_in["problem"] or SIGN_IN_HELP)
    return _sign_in["user"]


def slug(text: str, limit: int) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")
    return s[:limit].strip("-") or "run"


def kernel_slug(run_id: str, session: int) -> str:
    """Kaggle derives a notebook's address from its title (lower case, dashes) and caps its length."""
    tail = f"-s{session}"
    base = f"studio-{slug(run_id, 60)}"
    if len(base) + len(tail) > 50:
        base = base[:50 - len(tail) - 7] + "-" + hashlib.sha1(run_id.encode()).hexdigest()[:6]
    return base + tail


def dataset_digest(folder: Path) -> str:
    """Names and sizes of every file: the same data gets the same Kaggle dataset."""
    h = hashlib.sha1()
    for f in sorted(p for p in folder.rglob("*") if p.is_file()):
        h.update(f"{f.relative_to(folder).as_posix()}\0{f.stat().st_size}\n".encode())
    return h.hexdigest()


class KaggleAdapter(ComputeAdapter):
    """Runs trainings as Kaggle notebook sessions. Exports, predictions and analyses stay on this machine."""

    max_parallel = 1          # Kaggle's weekly GPU quota is shared; one training at a time
    stops_with_backend = False  # a session on Kaggle carries on; Resume picks it up again
    poll_every = 60.0         # seconds between status / log checks

    def __init__(self, entry, instance, cli: KaggleCli | None = None):
        super().__init__(entry, instance)
        from studio.plugins.compute import AdapterNotAvailable

        try:
            if cli is None:
                if importlib.util.find_spec("kaggle") is None:
                    raise KaggleError("Kaggle support isn't installed. In the project folder run:  "
                                      "uv sync --extra kaggle   then sign in with:  uv run kaggle auth login")
                cli = KaggleCli()
                self.user = _signed_in_user(cli)   # cached: the Compute screen asks often
            else:
                self.user = cli.username()
        except KaggleError as e:
            raise AdapterNotAvailable(str(e)) from None
        self.cli = cli
        self._sessions: dict[int, KaggleRun] = {}
        self._local = None  # short jobs (export, predict, analyze) of Kaggle runs run on this machine

    def setting(self, key: str, default: Any) -> Any:
        if key in self.instance.config:
            return self.instance.config[key]
        field = next((f for f in self.entry.fields if f.key == key), None)
        return field.default if field is not None and field.default is not None else default

    def hardware(self) -> dict[str, Any]:
        return {"accelerator": self.setting("acc", self.instance.gpu),
                "accelerator_memory_gb": self.instance.vram or None, "account": self.user}

    def local(self):
        if self._local is None:
            from studio.plugins.compute.local import LocalAdapter

            self._local = LocalAdapter(self.entry, self.instance)
        return self._local

    def start(self, job: Job) -> None:
        if job.kind not in ("train", "resume"):
            self.local().start(job)
            return
        acc = str(self.setting("acc", self.instance.gpu))
        session = KaggleRun(job, self.cli, self.user,
                            accelerator=next((v for k, v in ACCELERATORS.items() if acc.upper().startswith(k)), None),
                            session_hours=float(self.setting("session_hours", 11)),
                            max_sessions=int(self.setting("max_sessions", 3)), poll_every=self.poll_every)
        self._sessions[job.id] = session
        session.start()

    def poll(self, job: Job) -> int | None:
        if job.kind not in ("train", "resume"):
            return self.local().poll(job)
        session = self._sessions.get(job.id)
        if session is None or session.is_alive():
            return None
        self._sessions.pop(job.id, None)
        return session.exit_code

    def kill(self, job: Job) -> None:
        if job.kind not in ("train", "resume"):
            self.local().kill(job)
            return
        session = self._sessions.get(job.id)
        if session is not None:
            session.kill()

    def running(self) -> list[int]:
        local = self._local.running() if self._local else []
        return [i for i, s in self._sessions.items() if s.is_alive()] + local


class KaggleRun(threading.Thread):
    """One training job on Kaggle, from upload to the last session's results."""

    def __init__(self, job: Job, cli: KaggleCli, user: str, accelerator: str | None, session_hours: float,
                 max_sessions: int, poll_every: float, sleep: Callable[[float], None] = time.sleep):
        super().__init__(name=f"kaggle-job-{job.id}", daemon=True)
        self.job, self.cli, self.user = job, cli, user
        self.accelerator, self.session_hours, self.max_sessions = accelerator, session_hours, max_sessions
        self.poll_every, self.sleep = poll_every, sleep
        self.run_dir = Path(job.run_dir)
        self.exit_code: int | None = None
        self._killed = threading.Event()
        self._stop_noted = False
        self.state: dict[str, Any] = {}

    # ------------------------------------------------------------------ small helpers
    def log(self, text: str) -> None:
        self.job.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.job.log_path.open("a", encoding="utf-8") as f:
            f.write(text if text.endswith("\n") else text + "\n")

    def progress(self, data: dict[str, Any]) -> None:
        data = {**data, "updated": round(time.time(), 3)}
        tmp = self.run_dir / "progress.json.tmp"
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(self.run_dir / "progress.json")

    def say(self, message: str, phase: str = "preparing") -> None:
        self.log(f"Kaggle: {message}")
        self.progress({"phase": phase, "message": message})

    def save_state(self) -> None:
        (self.run_dir / STATE_FILE).write_text(json.dumps(self.state, indent=2), encoding="utf-8")

    def stop_requested(self) -> bool:
        return (self.run_dir / ".stop").exists()

    def kill(self) -> None:
        self._killed.set()

    def registry_dir(self) -> Path | None:
        cmd = self.job.command
        return Path(cmd[cmd.index("--registry") + 1]) if "--registry" in cmd else None

    # ------------------------------------------------------------------ the job
    def run(self) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.log(f"\n=== {datetime.now():%Y-%m-%d %H:%M:%S} job {self.job.id} ({self.job.kind}) on Kaggle "
                 f"as {self.user}")
        try:
            self.exit_code = self._run()
        except Exception as e:  # shown on the run page: the last log line is the job's error
            self.progress({"phase": "failed", "message": str(e)})
            self.log(f"Kaggle run failed: {e}")
            self.exit_code = 1

    def _run(self) -> int:
        try:
            self.state = json.loads((self.run_dir / STATE_FILE).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.state = {}
        if self.job.kind == "train":
            self.state = self._new_state()
        elif not self.state.get("sessions"):
            raise KaggleError("this run didn't train on Kaggle, so its checkpoints aren't there. "
                              "Resume it on This machine instead.")
        self.save_state()
        if not self.state.get("dataset"):
            self.state["dataset"] = self._upload_dataset()
            self.save_state()

        # A Resume first deals with a session whose results never came home (the app was closed meanwhile):
        # it waits for it if it's still going, or collects it if it has ended.
        sessions = self.state["sessions"]
        pending = self.job.kind == "resume" and bool(sessions) and not sessions[-1].get("collected")
        while True:
            if self._killed.is_set():
                return KILLED_EXIT
            if not pending:
                if len(sessions) >= self.max_sessions:
                    self.say(f"stopped after {self.max_sessions} sessions (the limit set for this compute). "
                             "Resume continues in a new session.", phase="stopped")
                    return STOPPED_EXIT
                self._push_session()
            pending = False
            ref = sessions[-1]["kernel"]
            status = self._follow(ref)
            if status == "killed":
                return KILLED_EXIT
            run_status = self._collect(ref, status)
            sessions[-1]["collected"] = True
            self.save_state()
            if run_status == "finished":
                return 0
            if run_status != "stopped":
                raise KaggleError(self._failure_reason(status))
            if self.stop_requested() or self._stop_noted:
                (self.run_dir / ".stop").unlink(missing_ok=True)
                self.say("stopped as asked; Resume continues in a new Kaggle session.", phase="stopped")
                return STOPPED_EXIT
            self.log("Kaggle: the session reached its time limit; starting the next one from its checkpoint.")

    def _new_state(self) -> dict[str, Any]:
        from studio.core.config import parse_run_config
        from studio.core.registry import load_registry
        from studio.runner.train import prepare

        config_yaml = self.job.info["config_yaml"]
        import yaml

        cfg = parse_run_config(yaml.safe_load(config_yaml))
        reg = load_registry(self.registry_dir())
        run = prepare(cfg, reg, base=self.job.cwd)
        return {"user": self.user, "config_yaml": config_yaml, "data_path": run.dataset.path,
                "dataset": None, "sessions": [], "accelerator": self.accelerator}

    # ------------------------------------------------------------------ data
    def _upload_dataset(self) -> str:
        local = Path(self.state["data_path"])
        local = local if local.is_absolute() else Path(self.job.cwd) / local
        if not local.is_dir():
            raise KaggleError(f"the dataset folder {local} isn't on this machine")
        name = f"studio-data-{slug(local.name, 24)}-{dataset_digest(local)[:8]}"
        ref = f"{self.user}/{name}"
        status = self.cli.dataset_status(ref)
        if status is None:
            files = sum(1 for p in local.rglob("*") if p.is_file())
            self.say(f"uploading the dataset ({files} files) as a private Kaggle dataset, {name}. "
                     "This happens once per dataset.")
            staging = self.run_dir / ".kaggle-upload" / name
            shutil.rmtree(staging.parent, ignore_errors=True)
            shutil.copytree(local, staging)
            info = self._dataset_license()
            (staging / "dataset-metadata.json").write_text(json.dumps({
                "title": name, "id": ref, "licenses": [{"name": info}],
                "subtitle": "Uploaded by Training Studio for training runs",
            }), encoding="utf-8")
            try:
                self.cli.dataset_create(staging)
            finally:
                shutil.rmtree(staging.parent, ignore_errors=True)
        waited = 0.0
        while (status := self.cli.dataset_status(ref)) != "ready":
            if self._killed.is_set():
                raise KaggleError("stopped while the dataset was being prepared on Kaggle")
            if status is not None and "error" in status:
                raise KaggleError(f"Kaggle couldn't process the dataset {ref}: {status}")
            if waited > 3600:
                raise KaggleError(f"the dataset {ref} wasn't ready on Kaggle after an hour")
            self.say("waiting for Kaggle to finish processing the dataset")
            self.sleep(min(self.poll_every, 15))
            waited += min(self.poll_every, 15) or 1
        self.log(f"Kaggle: dataset ready: {ref}")
        return ref

    def _dataset_license(self) -> str:
        import yaml

        cfg = yaml.safe_load(self.state["config_yaml"]) or {}
        lic = (cfg.get("dataset") or {}).get("license", "") if isinstance(cfg.get("dataset"), dict) else ""
        return LICENSES.get(str(lic).strip().lower(), "unknown")

    # ------------------------------------------------------------------ sessions
    def _push_session(self) -> None:
        n = len(self.state["sessions"]) + 1
        kslug = kernel_slug(self.run_dir.name, n)
        ref = f"{self.user}/{kslug}"
        prev = self.state["sessions"][-1]["kernel"] if self.state["sessions"] else None
        params = {"config_yaml": remote_config(self.state["config_yaml"]), "data_dir": "/kaggle/input",
                  "data_name": self.state["dataset"].split("/", 1)[1], "work_dir": "/kaggle/working",
                  "session_hours": self.session_hours, "registry_dir": self.registry_dir()}
        if prev:
            params.update(resume_dir="/kaggle/input", resume_name=prev.split("/", 1)[1])
        folder = self.run_dir / ".kaggle-push" / kslug
        shutil.rmtree(folder.parent, ignore_errors=True)
        folder.mkdir(parents=True)
        (folder / "run.py").write_text(session_script(params), encoding="utf-8")
        meta = {"id": ref, "title": kslug, "code_file": "run.py", "language": "python", "kernel_type": "script",
                "is_private": True, "enable_gpu": True, "enable_internet": True,
                "dataset_sources": [self.state["dataset"]], "kernel_sources": [prev] if prev else [],
                "competition_sources": [], "model_sources": []}
        if self.accelerator:
            meta["machine_shape"] = self.accelerator
        (folder / "kernel-metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        self.say(f"starting session {n} on Kaggle ({ref})")
        try:
            self.cli.kernel_push(folder, self.accelerator)
        finally:
            shutil.rmtree(folder.parent, ignore_errors=True)
        self.state["sessions"].append({"kernel": ref, "started": datetime.now().isoformat(timespec="seconds")})
        self.save_state()

    def _follow(self, ref: str) -> str:
        """Watch a session until it ends, mirroring its log, progress and metrics here. Returns Kaggle's status."""
        n = len(self.state["sessions"])
        mirror = MetricsMirror(self.run_dir)
        lines_seen = 0
        while True:
            if self._killed.is_set():
                try:
                    self.cli.kernel_delete(ref)
                    self.say(f"force stop: deleted the Kaggle notebook {ref}; that session's work is lost.",
                             phase="stopped")
                except KaggleError as e:
                    self.log(f"Kaggle: couldn't delete {ref}: {e}")
                return "killed"
            if self.stop_requested() and not self._stop_noted:
                self._stop_noted = True
                self.log("Kaggle: Stop noted. Kaggle can't stop a running session from outside, so this session "
                         "runs to its end and no new one starts. Force stop ends it now but loses its work.")
            try:
                status = self.cli.kernel_status(ref)
            except KaggleError as e:
                self.log(f"Kaggle: couldn't read the session's status ({e}); trying again")
                status = "running"
            if status in ("queued",):
                self.progress({"phase": "preparing", "message": f"session {n}: waiting for a Kaggle GPU"})
            else:
                lines_seen = self._mirror(ref, n, mirror, lines_seen)
            if status in ("complete", "error", "cancelled"):
                self._mirror(ref, n, mirror, lines_seen)
                return status
            self.sleep(self.poll_every)

    def _mirror(self, ref: str, n: int, mirror: MetricsMirror, lines_seen: int) -> int:
        try:
            text = self.cli.kernel_logs(ref)
        except KaggleError:
            return lines_seen
        lines = log_text_lines(text)
        if len(lines) > lines_seen:
            self.log("\n".join(lines[lines_seen:]))
        progress = None
        for kind, payload in read_markers(text):
            if kind == "METRIC":
                mirror.add(payload)
            elif kind == "PROGRESS":
                progress = payload
        mirror.write()
        if progress:
            extra = " · stopping at the end of this session" if self._stop_noted else ""
            self.progress({**progress, "message": f"on Kaggle, session {n}{extra}"})
        return max(lines_seen, len(lines))

    def _collect(self, ref: str, kaggle_status: str) -> str:
        """Bring the session's run folder home. Returns the run's status (finished | stopped | failed)."""
        self.progress({"phase": "evaluating", "message": "downloading the results from Kaggle"})
        tmp = self.run_dir / ".kaggle-download"
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir()
        try:
            try:
                self.cli.kernel_output(ref, tmp, r"^run/(?!checkpoints/)")
            except KaggleError:
                pass
            src = tmp / "run"
            if not (src / "run.json").exists():   # the pattern isn't understood everywhere: take everything
                self.cli.kernel_output(ref, tmp)
            if not (src / "run.json").exists():
                return "failed"
            for item in src.iterdir():
                if item.name in (".lock", ".stop", "checkpoints"):
                    continue
                dest = self.run_dir / item.name
                if item.is_dir():
                    shutil.rmtree(dest, ignore_errors=True)
                    shutil.copytree(item, dest)
                else:
                    shutil.copy2(item, dest)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        localize_run(self.run_dir, self.state["config_yaml"], self.state["data_path"])
        info = json.loads((self.run_dir / "run.json").read_text(encoding="utf-8"))
        info["compute"] = "kaggle"
        info.setdefault("kaggle", {})["sessions"] = [s["kernel"] for s in self.state["sessions"]]
        (self.run_dir / "run.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
        status = info.get("status") or "failed"
        self.progress({"phase": {"finished": "done"}.get(status, status), "percent": 100 if status == "finished"
                       else None, "message": f"results of Kaggle session {len(self.state['sessions'])} are here"})
        return status

    def _failure_reason(self, kaggle_status: str) -> str:
        try:
            info = json.loads((self.run_dir / "run.json").read_text(encoding="utf-8"))
            if info.get("error"):
                return str(info["error"])
        except (OSError, ValueError):
            pass
        return (f"the Kaggle session ended with status '{kaggle_status}' and no results. "
                "Its log above shows why (for example a missing phone verification for GPUs, or the weekly "
                "GPU quota used up).")
