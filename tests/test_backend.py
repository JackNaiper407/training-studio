"""Backend API tests. Most use a fake compute adapter, so they're fast and need no training; one test at the end
trains a tiny model through the API for real (separate process, on CPU) and exports it."""

import json
import shutil
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from studio.backend.app import BackendSettings, create_app
from studio.core.registry import default_registry_dir
from studio.plugins.compute import ComputeAdapter, load_adapter
from studio.runner.progress import STOP_FILE


class FakeAdapter(ComputeAdapter):
    """Records jobs instead of running them; tests decide when and how they end."""

    this_machine = True
    instances: list["FakeAdapter"] = []

    def __init__(self, entry, instance):
        super().__init__(entry, instance)
        self.started, self.killed, self.codes = [], [], {}
        FakeAdapter.instances.append(self)

    def hardware(self):
        return {"device": "cpu", "accelerator": None, "accelerator_memory_gb": None, "cpu": "Test CPU",
                "ram_gb": 8.0}

    def start(self, job):
        self.started.append(job)

    def poll(self, job):
        return self.codes.get(job.id)

    def kill(self, job):
        self.killed.append(job.id)
        self.codes[job.id] = 1


def fake_factory(entry, instance):
    return FakeAdapter(entry, instance) if entry.id == "local" else load_adapter(entry, instance)


def run_config(tiny_detector, data, **extra):
    cfg = {
        "task": "detection", "name": "tiny",
        "model": {"ref": str(tiny_detector), "plugin": "hf", "license": "Apache-2.0", "lic": "green"},
        "dataset": {"path": str(data), "format": "COCO JSON", "license": "CC BY 4.0", "lic": "green"},
        "device": "cpu", "preset": "fast",
        "settings": {"epochs": 2, "batch": 2, "imgsz": 512, "warmup": 0, "patience": 0},
        "tracking": "none",
    }
    cfg.update(extra)
    return cfg


@pytest.fixture
def api(tmp_path):
    FakeAdapter.instances.clear()
    reg = tmp_path / "registry"
    shutil.copytree(default_registry_dir(), reg)
    app = create_app(BackendSettings(home=tmp_path / "home", registry_dir=reg, start_worker=False,
                                     adapter_factory=fake_factory, event_interval=0.01))
    with TestClient(app) as client:
        client.backend = app.state.backend
        yield client


def fake():
    return FakeAdapter.instances[-1]


def write_run(folder: Path, **info):
    """A run folder as `studio train` leaves it (enough for the API)."""
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "config.yaml").write_text("task: detection\n", encoding="utf-8")
    base = {"status": "finished", "name": folder.name, "task": "detection", "license_class": "green",
            "model": {"id": "rtdetr18", "ref": "PekingU/rtdetr_v2_r18vd", "plugin": "hf"},
            "dataset": {"id": "smoking", "path": "data/smoking", "splits": {"train": {"images": 10},
                                                                            "valid": {"images": 2}}},
            "settings": {"epochs": 10, "imgsz": 512, "batch": 4}, "device": {"type": "cpu"},
            "eval": {"mAP50": 0.5, "Recall": 0.4}, "eval_split": "test",
            "train": {"seconds": 100.0, "train_images": 10, "epochs_run": 10}}
    base.update(info)
    (folder / "run.json").write_text(json.dumps(base), encoding="utf-8")
    return folder


# --------------------------------------------------------------------------- basics
def test_health_registry_and_compute(api):
    assert api.get("/api/health").json()["ok"] is True
    reg = api.get("/api/registry").json()
    assert {"tasks", "plugins", "models", "adapters", "compute", "datasets", "projects", "gpus"} <= set(reg)
    assert api.get("/api/registry/tasks").status_code == 200
    assert api.get("/api/registry/nope").status_code == 404

    compute = {c["id"]: c for c in api.get("/api/compute").json()}
    local = compute["local"]
    assert local["this_machine"] and local["state"] == "idle"
    assert local["gpu"] == "No GPU (Test CPU)"          # detected hardware, not the registry's sample value
    # Kaggle can run jobs once installed and signed in; here it says what to do instead.
    assert compute["kaggle"]["state"] == "unavailable" and "kaggle auth login" in compute["kaggle"]["problem"]
    assert compute["a100"]["state"] == "unavailable" and "can't run jobs from the app yet" in compute["a100"]["problem"]


def test_registry_add_validates_and_saves(api):
    entry = {"id": "my-task", "name": "My task", "formats": ["CSV"], "metrics": ["Accuracy"], "kind": "tabular"}
    r = api.post("/api/registry/task", json=entry)
    assert r.status_code == 201, r.text
    saved = json.loads((api.backend.registry_dir / "tasks.json").read_text(encoding="utf-8"))
    assert saved[-1] == entry                              # only what was given, in the file's short keys
    assert any(t["id"] == "my-task" for t in api.get("/api/registry/tasks").json())

    r = api.post("/api/registry/task", json=entry)         # duplicate id
    assert r.status_code == 422 and any("duplicate" in p for p in r.json()["detail"]["problems"])
    r = api.post("/api/registry/model", json={"id": "m", "name": "M", "ref": "x/y", "task": "nope",
                                              "plugin": "hf", "lic": "green", "license": "MIT"})
    assert r.status_code == 422 and any("unknown task 'nope'" in p for p in r.json()["detail"]["problems"])
    assert api.post("/api/registry/wizard", json={}).status_code == 422


def test_unchanged_registry_files_survive_a_round_trip():
    """Adding an entry rewrites one file; every other entry in it must come back exactly as it was."""
    from studio.core.registry import COLLECTIONS, load_registry

    reg = load_registry()
    for name, entry_type in COLLECTIONS.items():
        raw = json.loads((default_registry_dir() / f"{name}.json").read_text(encoding="utf-8"))
        for item in raw:
            again = entry_type.model_validate(item).model_dump(mode="json", by_alias=True, exclude_unset=True, exclude_none=True)
            assert again == item, (name, item.get("id"))
    assert reg.compute_instance("local").adapter == "local"


def test_config_check_and_estimate(api, tiny_detector, coco_dataset):
    r = api.post("/api/config/check", json={"config": run_config(tiny_detector, coco_dataset, subset=4)})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["license_class"] == "green" and body["settings"]["epochs"] == 2
    est = body["estimate"]
    assert est["train_images"] == 4 and est["steps"] == 4 and est["device"] == "cpu"
    assert est["seconds"] > 0 and est["time"].startswith("about") and "rough default" in est["basis"]
    assert est["memory"]["available_gb"] == 8.0 and est["license"]["class"] == "green"
    assert "task: detection" in body["config_yaml"]

    r = api.post("/api/config/check", json={"config_yaml": "task: detection\nmodel: nope\ndataset: smoking\n"})
    assert r.status_code == 422 and any("model" in p for p in r.json()["detail"]["problems"])
    r = api.post("/api/estimate", json={"config_yaml": "task: [unclosed"})
    assert r.status_code == 422


def test_estimate_learns_from_earlier_runs(api, tiny_detector, coco_dataset):
    write_run(api.backend.home / "runs" / "earlier-run")
    est = api.post("/api/estimate", json={"config": run_config(tiny_detector, coco_dataset)}).json()
    assert est["basis"] == "measured from 1 earlier run on this machine"


# --------------------------------------------------------------------------- the run lifecycle
def test_run_lifecycle_queue_start_progress_finish(api, tiny_detector, coco_dataset):
    r = api.post("/api/runs", json={"config": run_config(tiny_detector, coco_dataset)})
    assert r.status_code == 201, r.text
    run = r.json()
    rid, folder = run["id"], Path(run["folder"])
    assert rid.startswith("tiny-") and run["status"] == "queued" and run["can_stop"]
    assert run["model"]["ref"] == str(tiny_detector)        # known before the run starts
    assert folder.parent == api.backend.home / "runs"

    api.backend.worker.tick()
    (job,) = fake().started
    assert job.command[:2] == ["train", str(api.backend.home / ".studio" / "configs" / f"job-{job.id}.yaml")]
    assert "--run-dir" in job.command and "--no-progress" in job.command
    assert api.get(f"/api/runs/{rid}").json()["status"] == "running"

    # The runner writes these as it goes.
    write_run(folder, status="running", eval=None)
    (folder / "progress.json").write_text(json.dumps({"phase": "training", "step": 3, "total_steps": 6,
                                                      "percent": 50.0, "eta_seconds": 30}), encoding="utf-8")
    (folder / "metrics.jsonl").write_text('{"step": 1, "loss": 9.0}\n{"step": 2, "loss": 8.0}\n{"step": 3',
                                          encoding="utf-8")
    view = api.get(f"/api/runs/{rid}").json()
    assert view["progress"]["percent"] == 50.0 and view["progress"]["eta_seconds"] == 30
    m = api.get(f"/api/runs/{rid}/metrics").json()
    assert [row["step"] for row in m["rows"]] == [1, 2]   # the half-written line waits for the next call
    assert api.get(f"/api/runs/{rid}/metrics", params={"since": m["next"]}).json()["rows"] == []

    write_run_files_finished(folder)
    fake().codes[job.id] = 0
    api.backend.worker.tick()
    view = api.get(f"/api/runs/{rid}").json()
    assert view["status"] == "finished" and view["eval"]["mAP50"] == 0.5
    assert view["progress"]["eta_seconds"] is None and not view["can_stop"] and not view["can_resume"]
    assert api.get(f"/api/runs/{rid}/eval").json()["metrics"]["mAP50"] == 0.5
    # ...and its mistake analysis for the Evaluate screen starts right away (a short job).
    assert [(j["kind"], j["status"]) for j in view["jobs"]] == [("train", "finished"), ("analyze", "running")]

    # Live events for a finished run: one status event, the metrics, then end.
    with api.stream("GET", f"/api/runs/{rid}/events") as s:
        text = "".join(s.iter_text())
    events = [block.split("\n")[0] for block in text.strip().split("\n\n")]
    assert events[0] == "event: status" and events[-1] == "event: end" and "event: metrics" in events


def write_run_files_finished(folder: Path):
    info = json.loads((folder / "run.json").read_text(encoding="utf-8"))
    info.update(status="finished", eval={"mAP50": 0.5, "Recall": 0.4})
    (folder / "run.json").write_text(json.dumps(info), encoding="utf-8")
    (folder / "eval.json").write_text(json.dumps({"metrics": info["eval"]}), encoding="utf-8")
    (folder / "metrics.jsonl").write_text('{"step": 1, "loss": 9.0}\n{"step": 2, "loss": 8.0}\n', encoding="utf-8")


def test_one_training_at_a_time_on_this_machine(api, tiny_detector, coco_dataset):
    ids = [api.post("/api/runs", json={"config": run_config(tiny_detector, coco_dataset)}).json()["id"]
           for _ in range(2)]
    assert ids[0] != ids[1]                                    # same name and second: still distinct
    api.backend.worker.tick()
    assert len(fake().started) == 1
    assert [api.get(f"/api/runs/{i}").json()["status"] for i in ids] == ["running", "queued"]
    assert api.get("/api/compute").json()[0]["queued"] == 1

    # Cancel the queued one; stop the running one (a .stop file: it saves a checkpoint, then ends).
    assert api.post(f"/api/runs/{ids[1]}/stop").json()["status"] == "cancelled"
    assert api.post(f"/api/runs/{ids[0]}/stop").json()["status"] == "stopping"
    folder = Path(api.get(f"/api/runs/{ids[0]}").json()["folder"])
    assert (folder / STOP_FILE).exists()

    write_run(folder, status="stopped", error="stopped at step 2 of 6")
    fake().codes[fake().started[0].id] = 3                    # `studio train` exit code for a stop
    api.backend.worker.tick()
    view = api.get(f"/api/runs/{ids[0]}").json()
    assert view["status"] == "stopped" and view["can_resume"]
    assert api.post(f"/api/runs/{ids[0]}/stop").status_code == 409

    # Resume queues a job that continues the same folder.
    assert api.post(f"/api/runs/{ids[0]}/resume").json()["status"] == "queued"
    api.backend.worker.tick()
    assert fake().started[-1].command[:3] == ["train", "--resume", str(folder)]
    assert api.post(f"/api/runs/{ids[0]}/resume").status_code == 409   # already running


def test_force_stop_and_failed_runs(api, tiny_detector, coco_dataset):
    rid = api.post("/api/runs", json={"config": run_config(tiny_detector, coco_dataset)}).json()["id"]
    api.backend.worker.tick()
    api.post(f"/api/runs/{rid}/stop", params={"force": True})
    assert fake().killed
    api.backend.worker.tick()
    assert api.get(f"/api/runs/{rid}").json()["status"] == "stopped"

    rid = api.post("/api/runs", json={"config": run_config(tiny_detector, coco_dataset)}).json()["id"]
    api.backend.worker.tick()
    job = fake().started[-1]
    job.log_path.parent.mkdir(parents=True, exist_ok=True)
    job.log_path.write_text("=== job\nx can't be trained (1 problem):\n  - data_path: folder not found: x\n",
                            encoding="utf-8")
    fake().codes[job.id] = 1
    api.backend.worker.tick()
    view = api.get(f"/api/runs/{rid}").json()
    assert view["status"] == "failed" and "folder not found" in view["error"]
    assert api.get(f"/api/runs/{rid}/logs").json()["lines"][-1].endswith("folder not found: x")


def test_create_run_rejects_bad_configs(api, tiny_detector, coco_dataset, tmp_path):
    r = api.post("/api/runs", json={"config": run_config(tiny_detector, tmp_path / "missing")})
    assert r.status_code == 422 and any("folder not found" in p for p in r.json()["detail"]["problems"])
    r = api.post("/api/runs", json={"config": run_config(tiny_detector, coco_dataset, compute="kaggle")})
    assert r.status_code == 422 and "can't run jobs" in r.json()["detail"]["message"]
    r = api.post("/api/runs", json={"config": run_config(tiny_detector, coco_dataset), "config_yaml": "x: 1"})
    assert r.status_code == 422
    assert api.get("/api/runs/nope").status_code == 404


# --------------------------------------------------------------------------- runs made elsewhere, restarts
def test_command_line_runs_are_listed(api):
    runs = api.backend.home / "runs"
    write_run(runs / "cli-finished")
    write_run(runs / "cli-power-cut", status="running", eval=None)   # nothing holds its lock any more
    views = {v["id"]: v for v in api.get("/api/runs").json()}
    assert views["cli-finished"]["status"] == "finished"
    assert views["cli-power-cut"]["status"] == "stopped" and views["cli-power-cut"]["can_resume"]
    assert "ended unexpectedly" in views["cli-power-cut"]["note"]
    assert api.get("/api/runs", params={"status": "stopped"}).json()[0]["id"] == "cli-power-cut"


def test_restart_settles_jobs_left_running(api, tiny_detector, coco_dataset):
    rid = api.post("/api/runs", json={"config": run_config(tiny_detector, coco_dataset)}).json()["id"]
    api.backend.worker.tick()
    folder = Path(api.get(f"/api/runs/{rid}").json()["folder"])
    write_run(folder, status="finished")
    api.backend.worker._jobs.clear()          # as after a restart: the process isn't ours any more
    api.backend.worker.recover()
    assert api.get(f"/api/runs/{rid}").json()["jobs"][0]["status"] == "finished"


def test_compare(api):
    runs = api.backend.home / "runs"
    write_run(runs / "a")
    write_run(runs / "b", settings={"epochs": 20, "imgsz": 512, "batch": 4}, eval={"mAP50": 0.7, "Recall": 0.6})
    body = api.get("/api/compare", params={"ids": "a,b"}).json()
    assert body["metrics"] == ["mAP50", "Recall"] and body["differs"] == ["epochs"]
    assert [r["eval"]["mAP50"] for r in body["runs"]] == [0.5, 0.7]
    assert api.get("/api/compare", params={"ids": "a"}).status_code == 422
    assert api.get("/api/compare", params={"ids": "a,zzz"}).status_code == 404


def test_export_checks_license_and_format(api):
    runs = api.backend.home / "runs"
    write_run(runs / "green")
    write_run(runs / "yellow", license_class="yellow")
    (runs / "yellow" / "LICENSE-NOTE.txt").write_text("Model: AGPL-3.0\n", encoding="utf-8")
    write_run(runs / "unfinished", status="stopped")

    assert api.post("/api/runs/unfinished/export", json={}).status_code == 409
    assert api.post("/api/runs/green/export", json={"format": "gguf"}).json()["detail"]["formats"] == ["onnx"]
    r = api.post("/api/runs/yellow/export", json={"format": "onnx"})
    assert r.status_code == 409 and r.json()["detail"]["needs_confirmation"]
    assert "AGPL" in r.json()["detail"]["license_note"]

    job = api.post("/api/runs/yellow/export", json={"format": "onnx", "accept_license": True}).json()
    assert job["status"] == "queued" and job["kind"] == "export"
    api.backend.worker.tick()
    assert fake().started[-1].command == ["export", str(runs / "yellow"), "--format", "onnx", "--accept-license"]
    assert api.get("/api/jobs").json()[0]["id"] == job["id"]


# --------------------------------------------------------------------------- safety
def test_only_this_machine_and_its_pages_may_call(api):
    assert api.get("/api/health", headers={"host": "evil.example:8765"}).status_code == 400
    assert api.get("/api/health", headers={"host": "127.0.0.1:8765"}).status_code == 200
    r = api.post("/api/registry/task", json={}, headers={"origin": "https://evil.example"})
    assert r.status_code == 403
    r = api.post("/api/estimate", json={"config_yaml": "x: 1"}, headers={"origin": "http://localhost:5173"})
    assert r.status_code == 422      # allowed through; the config itself is what's wrong


# --------------------------------------------------------------------------- for real
def test_train_and_export_through_the_api_for_real(tiny_detector, coco_dataset, tmp_path):
    """A separate `studio` process trains the tiny model on CPU, then exports it; the API reports it all."""
    app = create_app(BackendSettings(home=tmp_path / "home", start_worker=False, event_interval=0.05))
    with TestClient(app) as api:
        worker = app.state.backend.worker
        rid = api.post("/api/runs", json={"config": run_config(tiny_detector, coco_dataset)}).json()["id"]

        def wait(check, seconds=300):
            end = time.time() + seconds
            while time.time() < end:
                worker.tick()
                if check():
                    return
                time.sleep(0.5)
            pytest.fail("timed out; log:\n" + "\n".join(api.get(f"/api/runs/{rid}/logs").json()["lines"]))

        wait(lambda: api.get(f"/api/runs/{rid}").json()["status"] not in ("queued", "running"))
        view = api.get(f"/api/runs/{rid}").json()
        assert view["status"] == "finished", view["error"]
        assert view["device"]["type"] == "cpu" and set(view["eval"]) == {"mAP50", "mAP50-95", "Precision", "Recall"}
        assert view["progress"]["phase"] == "done" and view["progress"]["step"] == view["progress"]["total_steps"]
        assert any("Evaluating on the test split" in line for line in api.get(f"/api/runs/{rid}/logs").json()["lines"])

        with api.stream("GET", f"/api/runs/{rid}/events") as s:
            text = "".join(s.iter_text())
        assert "event: metrics" in text and "event: log" in text and text.rstrip().endswith('"finished"}')

        # The finished training queued its mistake analysis; it runs `studio evaluate` for real.
        wait(lambda: api.get(f"/api/runs/{rid}/analysis").status_code == 200)
        analysis = api.get(f"/api/runs/{rid}/analysis").json()
        assert analysis["labels"] == ["cigarette", "smoking"] and analysis["totals"]["images"] == 3
        first = analysis["images"][0]["file"]
        assert api.get(f"/api/runs/{rid}/image", params={"split": "test", "file": first}).status_code == 200

        # Try it: upload an image and get the annotated copy back.
        img = next((coco_dataset / "test").glob("*.jpg"))
        p = api.post(f"/api/runs/{rid}/predict", files={"file": (img.name, img.read_bytes(), "image/jpeg")}).json()
        wait(lambda: api.get(f"/api/jobs/{p['id']}").json()["status"] not in ("queued", "running"))
        done = api.get(f"/api/jobs/{p['id']}").json()
        assert done["status"] == "finished", done["log"]
        shot = done["result"]["summary"]["images"][0]
        assert shot["file"] == img.name and api.get(f"/api/jobs/{p['id']}/files/{shot['annotated']}").status_code == 200

        job = api.post(f"/api/runs/{rid}/export", json={"format": "onnx"}).json()
        end = time.time() + 300
        while api.get(f"/api/jobs/{job['id']}").json()["status"] in ("queued", "running") and time.time() < end:
            worker.tick()
            time.sleep(0.5)
        done = api.get(f"/api/jobs/{job['id']}").json()
        assert done["status"] == "finished", done["log"]
        assert done["result"]["meta"]["labels"] == ["cigarette", "smoking"]
        assert api.get(f"/api/runs/{rid}").json()["exports"][0]["format"] == "onnx"


def test_resumed_runs_dont_teach_the_estimate(api, tiny_detector, coco_dataset):
    write_run(api.backend.home / "runs" / "resumed", resumes=[{"from_step": 3}])
    est = api.post("/api/estimate", json={"config": run_config(tiny_detector, coco_dataset)}).json()
    assert "rough default" in est["basis"]


# --------------------------------------------------------------------------- the app's screens (Step 5)
def _ui_client(tmp_path, ui_dir):
    from fastapi.testclient import TestClient

    from studio.backend.app import BackendSettings, create_app

    return TestClient(create_app(BackendSettings(home=tmp_path, start_worker=False, ui_dir=ui_dir)))


def test_serves_built_app_and_falls_back_to_index(tmp_path):
    ui = tmp_path / "dist"
    (ui / "assets").mkdir(parents=True)
    (ui / "index.html").write_text("<!doctype html><div id=root></div>", encoding="utf-8")
    (ui / "assets" / "app-123.js").write_text("console.log(1)", encoding="utf-8")
    (tmp_path / "secret.txt").write_text("nope", encoding="utf-8")
    with _ui_client(tmp_path, ui) as c:
        r = c.get("/")
        assert r.status_code == 200 and "id=root" in r.text and r.headers["cache-control"] == "no-cache"
        r = c.get("/assets/app-123.js")
        assert r.status_code == 200 and "immutable" in r.headers["cache-control"]
        assert c.get("/runs/some-run-id").text == c.get("/").text      # the app's own links work on reload
        assert c.get("/assets/missing.js").status_code == 404
        assert "nope" not in c.get("/../secret.txt").text
        assert "nope" not in c.get("/%2e%2e/secret.txt").text
        r = c.get("/api/does-not-exist")                               # API mistakes stay JSON 404s
        assert r.status_code == 404 and r.json()["detail"]["message"].startswith("no API route")
        assert c.get("/api/health").json()["ok"] is True
        assert c.get("/docs").status_code == 200


def test_explains_how_to_build_when_app_missing(tmp_path):
    with _ui_client(tmp_path, tmp_path / "no-such-dist") as c:
        r = c.get("/train")
        assert r.status_code == 200 and "npm run build" in r.text


# --------------------------------------------------------------------------- Colab (manual) and imported runs
def test_colab_notebook_for_a_config_and_importing_its_run(api, tmp_path):
    cfg = {"version": 1, "name": "colab run", "task": "detection", "model": "rtdetr18", "dataset": "smoking",
           "compute": "colab"}
    r = api.post("/api/colab", json={"config": cfg})
    assert r.status_code == 200, r.text
    assert 'filename="colab-run.ipynb"' in r.headers["content-disposition"]
    nb = r.json()
    assert nb["nbformat"] == 4 and any("studio_session.py" in "".join(c["source"]) for c in nb["cells"])
    assert api.post("/api/colab", json={"config": {**cfg, "model": "nope"}}).status_code == 422

    import zipfile

    archive = tmp_path / "colab-run.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("run.json", json.dumps({"name": "colab-run", "status": "finished", "task": "detection",
                                           "started": "2026-12-19T10:00:00", "dataset": {"path": "/content/data"}}))
        z.writestr("config.yaml", "task: detection\n")
        z.writestr("home-config.yaml", "version: 1\nname: colab-run\ntask: detection\nmodel: rtdetr18\n"
                                       "dataset: smoking\n")
    with archive.open("rb") as f:
        r = api.post("/api/runs/import", files={"file": ("colab-run.zip", f, "application/zip")})
    assert r.status_code == 201, r.text
    run = r.json()
    assert run["id"] == "colab-run-20261219-100000" and run["status"] == "finished"
    assert run["dataset"]["path"] == "data/smoking"                    # the registry dataset's path on this machine
    assert run["id"] in [v["id"] for v in api.get("/api/runs").json()]
    r = api.post("/api/runs/import", files={"file": ("notes.txt", b"hi", "text/plain")})
    assert r.status_code == 422
