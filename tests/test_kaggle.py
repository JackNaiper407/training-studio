"""The Kaggle compute adapter against a pretend Kaggle that really runs each pushed notebook (on this machine, in
folders laid out like Kaggle's inputs and outputs). Tiny random model, coloured squares, CPU, no network."""

import base64
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from studio.core.registry import load_registry
from studio.plugins.compute import AdapterNotAvailable, Job
from studio.plugins.compute.kaggle import KaggleAdapter, KaggleError, kernel_slug

from conftest import make_folder_dataset

REGISTRY = Path(__file__).resolve().parents[1] / "registry"


class FakeKaggle:
    """Kaggle as the adapter sees it. A push runs the notebook script at once; status then reads
    running -> complete; the output folder and log stay available, like Kaggle's."""

    def __init__(self, root: Path, first_session_hours: float = 11, fail_push: bool = False):
        self.root, self.input = root, root / "input"
        self.first_session_hours, self.fail_push = first_session_hours, fail_push
        self.datasets: dict[str, str] = {}
        self.created: list[dict] = []
        self.pushed: list[dict] = []
        self.status: dict[str, list[str]] = {}
        self.logs: dict[str, str] = {}
        self.deleted: list[str] = []

    def username(self):
        return "tester"

    def dataset_status(self, ref):
        return self.datasets.get(ref)

    def dataset_create(self, folder):
        meta = json.loads((folder / "dataset-metadata.json").read_text(encoding="utf-8"))
        shutil.copytree(folder, self.input / "datasets" / "tester" / meta["id"].split("/")[1],
                        ignore=shutil.ignore_patterns("dataset-metadata.json"))
        self.datasets[meta["id"]] = "ready"
        self.created.append(meta)

    def work(self, ref):
        return self.root / "sessions" / ref.split("/")[1] / "working"

    def kernel_push(self, folder, accelerator):
        meta = json.loads((folder / "kernel-metadata.json").read_text(encoding="utf-8"))
        ref = meta["id"]
        self.pushed.append({**meta, "accelerator": accelerator})
        if self.fail_push:
            self.status[ref], self.logs[ref] = ["error"], json.dumps([{"data": "No GPU quota left\n"}])
            return
        for src in meta["kernel_sources"]:  # an earlier notebook's output, mounted as an input
            shutil.copytree(self.work(src), self.input / "notebooks" / "tester" / src.split("/")[1],
                            dirs_exist_ok=True)
        script = (folder / "run.py").read_text(encoding="utf-8")
        encoded = re.search(r'PARAMS_B64 = "([^"]+)"', script).group(1)
        p = json.loads(base64.b64decode(encoded))
        assert p["data_dir"] == "/kaggle/input" and p["work_dir"] == "/kaggle/working"
        p.update(data_dir=str(self.input), work_dir=str(self.work(ref)), install=False, report_every=0.2)
        if "resume_dir" in p:
            p["resume_dir"] = str(self.input)
        if ref.endswith("-s1"):
            p["session_hours"] = self.first_session_hours
        local = folder.parent.parent / "fake-run.py"
        local.write_text(script.replace(encoded, base64.b64encode(json.dumps(p).encode()).decode()), encoding="utf-8")
        out = subprocess.run([sys.executable, str(local)], capture_output=True, text=True, encoding="utf-8",
                             timeout=600)
        assert out.returncode == 0, out.stdout[-2000:] + out.stderr[-2000:]
        self.logs[ref] = json.dumps([{"stream_name": "stdout", "data": line + "\n"}
                                     for line in out.stdout.splitlines()])
        self.status[ref] = ["running", "complete"]

    def kernel_status(self, ref):
        seq = self.status[ref]
        return seq.pop(0) if len(seq) > 1 else seq[0]

    def kernel_logs(self, ref):
        return self.logs[ref]

    def kernel_output(self, ref, dest, pattern=None):
        if self.work(ref).exists():
            shutil.copytree(self.work(ref), dest, dirs_exist_ok=True,
                            ignore=shutil.ignore_patterns("checkpoints") if pattern else None)

    def kernel_delete(self, ref):
        self.deleted.append(ref)


def adapter(fake, **config):
    reg = load_registry(REGISTRY)
    inst = reg.compute_instance("kaggle")
    inst = inst.model_copy(update={"config": {**inst.config, **config}})
    a = KaggleAdapter(reg.adapter("kaggle"), inst, cli=fake)
    a.poll_every = 0
    return a


def train_job(home: Path, model: Path, job_id=1, run_id="kaggle-test-run") -> Job:
    cfg = yaml.safe_dump({
        "version": 1, "name": "kaggle-test", "task": "classification",
        "model": {"ref": str(model), "plugin": "hf", "license": "Apache-2.0", "lic": "green"},
        "dataset": {"path": "data/shapes", "format": "Folder per class", "license": "CC BY 4.0", "lic": "green"},
        "compute": "kaggle", "preset": "fast", "tracking": "none",
        "settings": {"epochs": 2, "batch": 4, "warmup": 0, "patience": 0},
    }, sort_keys=False)
    run_dir = home / "runs" / run_id
    return Job(job_id, "train", run_dir, ["train", "cfg.yaml", "--run-dir", str(run_dir), "--no-progress",
                                          "--registry", str(REGISTRY)], home, run_dir / "train.log",
               {"config_yaml": cfg})


def run_job(a: KaggleAdapter, job: Job) -> int:
    a.start(job)
    a._sessions[job.id].join(timeout=900)
    return a.poll(job)


@pytest.fixture
def home(tmp_path):
    make_folder_dataset(tmp_path / "home" / "data" / "shapes")
    return tmp_path / "home"


def test_kaggle_run_uploads_once_continues_after_the_time_limit_and_comes_home(tmp_path, home, tiny_vit):
    fake = FakeKaggle(tmp_path / "kaggle", first_session_hours=0)   # session 1 runs out of time at once
    a = adapter(fake)
    assert a.hardware()["account"] == "tester"
    job = train_job(home, tiny_vit)
    assert run_job(a, job) == 0

    # one private dataset, two sessions; the second reads the first one's output
    assert len(fake.created) == 1 and fake.created[0]["licenses"] == [{"name": "CC-BY-4.0"}]
    s1, s2 = fake.pushed
    assert s1["id"].endswith("-s1") and s2["kernel_sources"] == [s1["id"]]
    assert all(p["is_private"] and p["enable_gpu"] and p["accelerator"] == "NvidiaTeslaT4" for p in fake.pushed)
    assert s1["dataset_sources"] == [fake.created[0]["id"]]

    run = job.run_dir
    info = json.loads((run / "run.json").read_text(encoding="utf-8"))
    assert info["status"] == "finished" and info["compute"] == "kaggle" and len(info["resumes"]) == 1
    assert info["dataset"]["path"] == "data/shapes"                       # points at this machine's copy
    assert "data/shapes" in (run / "config.yaml").read_text(encoding="utf-8")
    assert (run / "eval.json").exists() and (run / "model").is_dir() and not (run / "checkpoints").exists()
    assert json.loads((run / "progress.json").read_text(encoding="utf-8"))["phase"] == "done"
    rows = [json.loads(x) for x in (run / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if x]
    assert any("eval_loss" in r for r in rows)
    log = job.log_path.read_text(encoding="utf-8")
    assert "on Kaggle as tester" in log and "time limit" in log and "Continuing from the previous session" in log
    state = json.loads((run / "kaggle.json").read_text(encoding="utf-8"))
    assert [s["kernel"] for s in state["sessions"]] == [s1["id"], s2["id"]]
    assert not list(run.glob(".kaggle-*"))                                  # staging folders cleaned up

    # The same data again: no second upload.
    assert run_job(a, train_job(home, tiny_vit, job_id=2, run_id="kaggle-test-run-2")) == 0
    assert len(fake.created) == 1


def test_stop_ends_the_run_after_the_current_session(tmp_path, home, tiny_vit):
    fake = FakeKaggle(tmp_path / "kaggle", first_session_hours=0)
    a = adapter(fake)
    job = train_job(home, tiny_vit)
    job.run_dir.mkdir(parents=True)
    (job.run_dir / ".stop").write_text("stop", encoding="utf-8")   # Stop pressed while session 1 runs
    assert run_job(a, job) == 3
    assert len(fake.pushed) == 1 and not (job.run_dir / ".stop").exists()
    info = json.loads((job.run_dir / "run.json").read_text(encoding="utf-8"))
    assert info["status"] == "stopped"
    assert "can't stop a running session from outside" in job.log_path.read_text(encoding="utf-8")

    # Resume continues on Kaggle in a new session from session 1's output.
    resume = Job(2, "resume", job.run_dir, ["train", "--resume", str(job.run_dir), "--registry", str(REGISTRY)],
                 home, job.log_path, {})
    assert run_job(a, resume) == 0
    assert fake.pushed[-1]["kernel_sources"] == [fake.pushed[0]["id"]]


def test_a_session_that_fails_without_results_says_why(tmp_path, home, tiny_vit):
    fake = FakeKaggle(tmp_path / "kaggle", fail_push=True)
    job = train_job(home, tiny_vit)
    assert run_job(adapter(fake), job) == 1
    log = job.log_path.read_text(encoding="utf-8")
    assert "No GPU quota left" in log and "ended with status 'error'" in log


def test_resume_needs_a_run_that_trained_on_kaggle(tmp_path, home):
    run_dir = home / "runs" / "local-run"
    run_dir.mkdir(parents=True)
    job = Job(1, "resume", run_dir, ["train", "--resume", str(run_dir)], home, run_dir / "train.log", {})
    assert run_job(adapter(FakeKaggle(tmp_path)), job) == 1
    assert "Resume it on This machine" in job.log_path.read_text(encoding="utf-8")


def test_not_signed_in_is_explained():
    class SignedOut(FakeKaggle):
        def username(self):
            raise KaggleError("Not signed in to Kaggle. ... uv run kaggle auth login")

    with pytest.raises(AdapterNotAvailable, match="kaggle auth login"):
        adapter(SignedOut(Path(".")))


def test_short_jobs_of_kaggle_runs_run_on_this_machine(tmp_path, monkeypatch):
    a = adapter(FakeKaggle(tmp_path))
    started = []
    monkeypatch.setattr("studio.plugins.compute.local.LocalAdapter.start", lambda self, job: started.append(job.kind))
    a.start(Job(5, "analyze", tmp_path, ["evaluate", "x"], tmp_path, tmp_path / "a.log", {}))
    assert started == ["analyze"] and not a._sessions


def test_kernel_names_fit_kaggles_limit():
    assert kernel_slug("smoking-quick-test-20261219-165326", 2) == "studio-smoking-quick-test-20261219-165326-s2"
    long = kernel_slug("x" * 90, 12)
    assert len(long) <= 50 and long.endswith("-s12") and long != kernel_slug("y" * 90, 12)


def test_resume_after_the_app_was_closed_collects_the_session_it_missed(tmp_path, home, tiny_vit):
    fake = FakeKaggle(tmp_path / "kaggle")
    a = adapter(fake)
    job = train_job(home, tiny_vit)
    assert run_job(a, job) == 0
    # As if the app had closed before the session ended: its results never came home.
    state_path = job.run_dir / "kaggle.json"
    state = json.loads(state_path.read_text(encoding="utf-8"))
    state["sessions"][-1].pop("collected")
    state_path.write_text(json.dumps(state), encoding="utf-8")
    (job.run_dir / "eval.json").unlink()
    (job.run_dir / "run.json").unlink()

    resume = Job(2, "resume", job.run_dir, ["train", "--resume", str(job.run_dir), "--registry", str(REGISTRY)],
                 home, job.log_path, {})
    assert run_job(a, resume) == 0
    assert len(fake.pushed) == 1                       # no new session: the finished one was collected
    assert json.loads((job.run_dir / "run.json").read_text(encoding="utf-8"))["status"] == "finished"
    assert (job.run_dir / "eval.json").exists()
