"""The backend API (CLAUDE.md §3, D6): everything the app's screens need, over HTTP/JSON, plus live progress (SSE).

Start it with `studio serve`; interactive API docs are at /docs. It listens on this machine only by default and
has no login (single user, CLAUDE.md §11), so it checks the Host header (against DNS rebinding) and refuses
changes from web pages on other sites (Origin header).

Work happens in jobs (train, resume, export, predict, analyze) that a worker runs on a compute adapter; for "This machine" that's
a separate `studio` process, so a crash in training can't take the API down.
"""

from __future__ import annotations

import asyncio
import json
import re
import threading
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import yaml
from fastapi import Body, FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel

from studio.backend.estimates import estimate
from studio.backend.jobs import JobStore
from studio.backend.dataset_builder import add_dataset_builder_routes
from studio.backend.feedback import add_feedback_routes
from studio.data import hard_negatives
from studio.backend.media import add_media_routes, job_extras
from studio.backend.runs import compare, find_runs, read_json, read_log, read_metrics, run_view
from studio.backend.worker import Worker, log_tail
from studio.core.config import ConfigError, RunConfig, dump_run_config, parse_run_config
from studio.core.licenses import DESCRIPTION, needs_export_confirmation
from studio.core.registry import COLLECTIONS, KINDS, Registry, RegistryError, default_registry_dir, load_registry
from studio.plugins.compute import AdapterNotAvailable, load_adapter

API_VERSION = 1
LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1", "[::1]", "testserver"}
# Pages allowed to call the API from a browser: the dev UI (any localhost port) and the Tauri desktop shell.
ALLOWED_ORIGINS = r"^(https?://(localhost|127\.0\.0\.1|\[::1\])(:\d+)?|tauri://localhost|https?://tauri\.localhost)$"


@dataclass
class BackendSettings:
    home: Path = field(default_factory=Path.cwd)   # runs/, relative data paths and .studio/ (job database)
    registry_dir: str | Path | None = None
    host: str = "127.0.0.1"
    start_worker: bool = True                      # tests drive the worker by hand
    adapter_factory: Callable = load_adapter
    event_interval: float = 1.0                    # seconds between live-progress checks
    ui_dir: str | Path | None = None               # the built app (ui/dist); None = this repo's ui/dist
    # Clean shutdown on request (the desktop app): POST /api/shutdown with this token in the
    # X-Studio-Shutdown header calls request_shutdown. None = the endpoint is switched off.
    shutdown_token: str | None = None
    request_shutdown: Callable[[], None] | None = None


def default_ui_dir() -> Path:
    return Path(__file__).resolve().parents[2] / "ui" / "dist"


NOT_BUILT = """<!doctype html><html lang="en"><meta charset="utf-8"><title>Training Studio</title>
<body style="font:16px/1.5 system-ui,sans-serif;max-width:640px;margin:48px auto;padding:0 16px">
<h1>Training Studio</h1>
<p>The backend is running, but the app's screens haven't been built on this machine yet.
In a terminal, in the project folder:</p>
<pre style="background:#eef;padding:12px;border-radius:8px">cd ui
npm install
npm run build</pre>
<p>Then reload this page. The API itself works already: <a href="/docs">API docs</a>.</p>
</body></html>
"""


def add_ui_routes(app: FastAPI, ui_dir: Path) -> None:
    """Serve the built app: its files, and index.html for every other path so the app's own links work
    (/runs/abc on reload). Checked per request, so building the app while the server runs just works."""
    ui_dir = ui_dir.resolve()
    index = ui_dir / "index.html"

    @app.get("/{path:path}", include_in_schema=False)
    def ui(path: str):
        if path == "api" or path.startswith("api/"):
            raise HTTPException(404, {"message": f"no API route /{path}"})
        if not index.is_file():
            return HTMLResponse(NOT_BUILT)
        if path:
            f = (ui_dir / path).resolve()
            if f.is_file() and f.is_relative_to(ui_dir):
                # Built assets have content hashes in their names, so they never change.
                cache = "public, max-age=31536000, immutable" if path.startswith("assets/") else "no-cache"
                return FileResponse(f, headers={"Cache-Control": cache})
            if path.startswith("assets/"):
                raise HTTPException(404, {"message": f"no file /{path}"})
        return FileResponse(index, headers={"Cache-Control": "no-cache"})


class ConfigBody(BaseModel):
    """A run config, as an object or as YAML text (the "View config" box)."""

    config: dict[str, Any] | None = None
    config_yaml: str | None = None


class ExportBody(BaseModel):
    format: str = "onnx"
    accept_license: bool = False


class Backend:
    """State shared by the routes: registry, job store, worker."""

    def __init__(self, settings: BackendSettings):
        self.settings = settings
        self.home = Path(settings.home).resolve()
        self.registry_dir = Path(settings.registry_dir).resolve() if settings.registry_dir else default_registry_dir()
        self.registry: Registry = load_registry(self.registry_dir)   # raises RegistryError
        self.store = JobStore(self.home / ".studio" / "jobs.db")
        self.worker = Worker(self.store, lambda: self.registry, self.home, self.registry_dir,
                             settings.adapter_factory)
        self._create_lock = threading.Lock()
        self._registry_lock = threading.Lock()

    # ------------------------------------------------------------------ helpers
    def parse_config(self, body: ConfigBody) -> RunConfig:
        if (body.config is None) == (body.config_yaml is None):
            raise ConfigError(["give the run config as 'config' (an object) or 'config_yaml' (text), not both"])
        data = body.config
        if body.config_yaml is not None:
            try:
                data = yaml.safe_load(body.config_yaml)
            except yaml.YAMLError as e:
                raise ConfigError([f"config_yaml: not valid YAML ({e})"]) from None
        return parse_run_config(data)

    def run_dirs(self) -> dict[str, Path]:
        return find_runs(self.home, self.store)

    def run_dir(self, run_id: str) -> Path:
        d = self.run_dirs().get(run_id)
        if d is None:
            raise HTTPException(404, {"message": f"no run '{run_id}'"})
        return d

    def local_compute(self) -> str:
        """The compute instance that is this machine (exports, predictions and analyses run here)."""
        local = next((c.id for c in self.registry.compute if self.compute_status(c.id)["this_machine"]), None)
        if local is None:
            raise HTTPException(422, {"message": "no 'This machine' compute in the registry to run this on"})
        return local

    def history(self) -> list[dict[str, Any]]:
        return [info for d in self.run_dirs().values() if (info := read_json(d / "run.json"))]

    def compute_status(self, compute_id: str) -> dict[str, Any]:
        reg = self.registry
        inst = reg.compute_instance(compute_id)
        entry = reg.adapter(inst.adapter) if inst else None
        out: dict[str, Any] = {"can_run_jobs": False, "this_machine": False, "hardware": None, "problem": None}
        try:
            adapter = self.worker.adapter(compute_id)
        except AdapterNotAvailable as e:
            out["problem"] = str(e)
        else:
            out.update(can_run_jobs=True, this_machine=adapter.this_machine, max_parallel=adapter.max_parallel,
                       hardware=adapter.hardware())
        jobs = self.store.list(status=("queued", "running"))
        running = [j for j in jobs if j.compute == compute_id and j.status == "running"]
        out["running"] = [{"job": j.id, "kind": j.kind, "run_id": j.run_id} for j in running]
        out["queued"] = sum(1 for j in jobs if j.compute == compute_id and j.status == "queued")
        out["state"] = ("busy" if running else "idle") if out["can_run_jobs"] else "unavailable"
        out["adapter"] = {"id": entry.id, "name": entry.name, "auto": entry.auto} if entry else None
        return out

    def estimate_for(self, cfg: RunConfig) -> tuple[Any, dict[str, Any], list[str]]:
        """Resolve a config and estimate it. Data problems are returned as warnings, not raised."""
        from studio.core.config import resolve_run
        from studio.data import DataError, summarize

        run = resolve_run(cfg, self.registry)
        counts, data_warnings = None, []
        if run.dataset.path:
            path = self.home / run.dataset.path
            if path.is_dir():
                try:
                    counts = {k: v["images"] for k, v in
                              summarize(path, run.dataset.format, check_files=False).splits.items()}
                except DataError as e:
                    data_warnings += e.problems
            else:
                data_warnings.append(f"data_path: folder not found: {run.dataset.path} (relative paths start "
                                     f"from {self.home})")
        status = self.compute_status(run.compute.id)
        est = estimate(run, self.registry, counts, run.compute, status["hardware"], self.history(),
                       local=status["this_machine"])
        if not status["can_run_jobs"] and not run.compute.manual:  # run by hand: config.py already says so
            est["warnings"].append(status["problem"])
        return run, est, data_warnings


def _problems(status: int, message: str, problems: list[str]) -> HTTPException:
    return HTTPException(status, {"message": message, "problems": problems})


def _sse(event: str, data: Any) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


def create_app(settings: BackendSettings | None = None) -> FastAPI:
    settings = settings or BackendSettings()
    backend = Backend(settings)
    local_only = settings.host in LOCAL_HOSTS

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if settings.start_worker:
            backend.worker.start()
        yield
        backend.worker.shutdown()
        backend.store.close()

    app = FastAPI(title="Training Studio", version=str(API_VERSION), lifespan=lifespan,
                  description="Backend of Training Studio: registry, runs, live progress, compare and export.")
    app.state.backend = backend
    app.add_middleware(CORSMiddleware, allow_origin_regex=ALLOWED_ORIGINS, allow_methods=["*"], allow_headers=["*"])

    @app.middleware("http")
    async def guard(request: Request, call_next):
        host = request.headers.get("host", "")
        host = host[: host.index("]") + 1] if host.startswith("[") else host.split(":")[0]
        if local_only and host not in LOCAL_HOSTS:
            return JSONResponse({"detail": {"message": f"host '{host}' not allowed"}}, status_code=400)
        origin = request.headers.get("origin")
        if request.method not in ("GET", "HEAD", "OPTIONS") and origin and not re.match(ALLOWED_ORIGINS, origin):
            return JSONResponse({"detail": {"message": f"requests from {origin} aren't allowed"}}, status_code=403)
        return await call_next(request)

    @app.exception_handler(ConfigError)
    async def config_error(_: Request, e: ConfigError):
        return JSONResponse({"detail": {"message": "the run config has problems", "problems": e.problems}}, 422)

    # ------------------------------------------------------------------ system
    @app.get("/api/health")
    def health():
        return {"ok": True, "api_version": API_VERSION, "home": str(backend.home),
                "registry": str(backend.registry_dir)}

    @app.post("/api/shutdown", status_code=202)
    def shutdown(request: Request):
        import hmac

        token = settings.shutdown_token
        if not token or settings.request_shutdown is None:
            raise HTTPException(404, {"message": "shutdown on request isn't switched on for this backend"})
        given = request.headers.get("x-studio-shutdown", "")
        if not hmac.compare_digest(given.encode(), token.encode()):
            raise HTTPException(403, {"message": "wrong shutdown token"})
        settings.request_shutdown()
        return {"ok": True, "message": "shutting down; running trainings on this machine save a checkpoint"}

    @app.get("/api/system")
    def system():
        from studio.runner.device import system_info

        return system_info()

    # ------------------------------------------------------------------ registry
    @app.get("/api/registry")
    def registry():
        return backend.registry.to_json_files()

    @app.get("/api/registry/{collection}")
    def registry_collection(collection: str):
        data = backend.registry.to_json_files()
        if collection not in data:
            raise HTTPException(404, {"message": f"no registry collection '{collection}'; use one of {sorted(data)}"})
        return data[collection]

    @app.post("/api/registry/{kind}", status_code=201)
    def registry_add(kind: str, entry: dict[str, Any] = Body(...)):
        """Validate an entry and add it to registry/<collection>.json (the "Validate and add" button)."""
        with backend._registry_lock:
            try:
                updated = backend.registry.with_entry(kind, entry)
            except RegistryError as e:
                raise _problems(422, f"the new {kind} entry has problems", e.problems) from None
            coll = KINDS[kind]
            clean = COLLECTIONS[coll].model_validate(entry).model_dump(mode="json", by_alias=True, exclude_unset=True,
                                                                         exclude_none=True)
            path = backend.registry_dir / f"{coll}.json"
            raw = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
            raw.append(clean)
            path.write_text(json.dumps(raw, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
            backend.registry = updated
        return {"kind": kind, "file": path.name, "entry": clean}

    @app.get("/api/projects")
    def projects():
        return [p.model_dump(by_alias=True) for p in backend.registry.projects]

    @app.get("/api/datasets")
    def datasets():
        out = []
        for d in backend.registry.datasets:
            item = d.model_dump(by_alias=True, exclude_none=True)
            item["available"] = bool(d.path) and (backend.home / d.path).is_dir()
            try:  # frames from false alarms, for the Train screen's "add hard negatives" option
                item["hard_negatives"] = hard_negatives.info(hard_negatives.root_for(backend.home, d.id))
            except ValueError:
                item["hard_negatives"] = None
            out.append(item)
        return out

    @app.get("/api/datasets/{dataset_id}/check")
    def dataset_check(dataset_id: str):
        """Read the dataset's files: images and boxes per split, classes, problems (the Data screen)."""
        from studio.data import DataError, summarize

        d = backend.registry.dataset(dataset_id)
        if d is None:
            raise HTTPException(404, {"message": f"no dataset '{dataset_id}'"})
        if not d.path:
            raise _problems(422, "the dataset has no path", [f"set 'path' for '{d.id}' in registry/datasets.json"])
        try:
            s = summarize(backend.home / d.path, d.format)
        except DataError as e:
            raise _problems(422, f"{d.path} can't be used", e.problems) from None
        return {"id": d.id, "path": d.path, "format": s.format, "splits": s.splits, "classes": s.classes,
                "ignored_categories": s.dropped_categories, "warnings": s.warnings}

    # ------------------------------------------------------------------ configs and estimates
    @app.post("/api/config/check")
    def config_check(body: ConfigBody):
        """Check a run config against the registry and estimate it (the Train screen, before Start)."""
        cfg = backend.parse_config(body)
        run, est, data_warnings = backend.estimate_for(cfg)
        return {
            "ok": True,
            "task": run.task.id, "model": run.model.__dict__, "plugin": run.plugin.id,
            "dataset": run.dataset.__dict__, "compute": run.compute.id, "preset": cfg.preset,
            "settings": run.settings, "subset": cfg.subset,
            "license_class": run.license_class, "license": DESCRIPTION[run.license_class],
            "warnings": run.warnings + data_warnings + est.pop("warnings"),
            "estimate": est,
            "config_yaml": dump_run_config(cfg),
        }

    @app.post("/api/estimate")
    def estimate_only(body: ConfigBody):
        _, est, data_warnings = backend.estimate_for(backend.parse_config(body))
        est["warnings"] = data_warnings + est["warnings"]
        return est

    # ------------------------------------------------------------------ compute
    @app.get("/api/compute")
    def compute():
        out = []
        for c in backend.registry.compute:
            item = c.model_dump(by_alias=True)
            item.update(backend.compute_status(c.id))
            hw = item["hardware"]
            if item["this_machine"] and hw:  # the real machine, never the registry's sample values
                item["gpu"] = hw.get("accelerator") or f"No GPU ({hw.get('cpu')})"
                item["vram"] = hw.get("accelerator_memory_gb") or 0
            out.append(item)
        return out

    # ------------------------------------------------------------------ runs
    @app.get("/api/runs")
    def runs(status: str | None = None):
        views = [run_view(i, d, backend.store) for i, d in backend.run_dirs().items()]
        if status:
            views = [v for v in views if v["status"] in status.split(",")]
        return sorted(views, key=lambda v: v.get("created") or v.get("started") or "", reverse=True)

    @app.post("/api/runs", status_code=201)
    def create_run(body: ConfigBody):
        """Check a config and queue it for training on its compute (the Start button)."""
        from studio.data import DataError, summarize
        from studio.runner.train import prepare

        cfg = backend.parse_config(body)
        run = prepare(cfg, backend.registry, base=backend.home)        # raises ConfigError
        try:
            summarize(backend.home / run.dataset.path, run.dataset.format, check_files=False)
        except DataError as e:
            raise _problems(422, f"the dataset at {run.dataset.path} can't be trained on", e.problems) from None
        status = backend.compute_status(run.compute.id)
        if not status["can_run_jobs"]:
            raise _problems(422, "the chosen compute can't run jobs", [f"compute: {status['problem']}"])

        name = cfg.name or f"{run.model.id or 'model'}-{run.dataset.id or 'data'}"
        name = re.sub(r"[^A-Za-z0-9_.-]+", "-", name).strip("-") or "run"
        with backend._create_lock:
            known = backend.run_dirs()
            base = Path(cfg.output_dir)
            base = base if base.is_absolute() else backend.home / base
            stem = f"{name}-{datetime.now():%Y%m%d-%H%M%S}"
            run_id, n = stem, 1
            while run_id in known or (base / run_id).exists():
                n += 1
                run_id = f"{stem}-{n}"
            run_dir = base / run_id
            summary = {
                "name": name, "task": run.task.id, "compute": run.compute.id, "preset": cfg.preset,
                "model": {"id": run.model.id, "ref": run.model.ref, "name": run.model.name, "plugin": run.plugin.id,
                          "license": run.model.license},
                "dataset": {"id": run.dataset.id, "name": run.dataset.name, "path": run.dataset.path,
                            "license": run.dataset.license},
                "license_class": run.license_class, "settings": run.settings, "subset": cfg.subset,
                "warnings": run.warnings,
            }
            backend.store.add("train", run_id, run_dir, run.compute.id,
                              {"config_yaml": dump_run_config(cfg), "summary": summary},
                              log_path=run_dir / "train.log")
        return run_view(run_id, run_dir, backend.store, detail=True)

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str):
        return run_view(run_id, backend.run_dir(run_id), backend.store, detail=True)

    @app.post("/api/runs/{run_id}/stop")
    def stop_run(run_id: str, force: bool = False):
        """Queued: cancel. Running: save a checkpoint at the current step, then stop (force: end it now)."""
        run_dir = backend.run_dir(run_id)
        job = backend.store.latest_for_run(run_id)
        if job is None or not job.active:
            raise HTTPException(409, {"message": "the run isn't queued or running in this app"})
        backend.worker.stop(job.id, force=force)
        return run_view(run_id, run_dir, backend.store)

    @app.post("/api/runs/{run_id}/resume")
    def resume_run(run_id: str):
        """Continue a stopped or failed run from its last complete checkpoint, on this machine."""
        run_dir = backend.run_dir(run_id)
        view = run_view(run_id, run_dir, backend.store)
        if not view["can_resume"]:
            raise HTTPException(409, {"message": f"a {view['status']} run can't be resumed"})
        compute_id = view.get("compute") or "local"
        status = backend.compute_status(compute_id)
        if not status["can_run_jobs"]:
            compute_id = "local"
        backend.store.add("resume", run_id, run_dir, compute_id, log_path=run_dir / "train.log")
        return run_view(run_id, run_dir, backend.store)

    @app.post("/api/colab")
    def colab(body: ConfigBody):
        """A Colab notebook that trains this config (Colab is run by hand: you open the notebook and run it)."""
        from studio.core.config import resolve_run
        from studio.plugins.compute.colab import colab_notebook

        cfg = backend.parse_config(body)                         # resolve_run below raises ConfigError
        run = resolve_run(cfg, backend.registry)
        if not cfg.name:  # named like a run started here: <model>-<dataset>
            cfg = cfg.model_copy(update={"name": f"{run.model.id or 'model'}-{run.dataset.id or 'data'}"})
        name = re.sub(r"[^A-Za-z0-9_.-]+", "-", cfg.name).strip("-") or "run"
        nb = colab_notebook(dump_run_config(cfg), backend.registry_dir)
        return Response(json.dumps(nb, indent=1), media_type="application/x-ipynb+json",
                        headers={"Content-Disposition": f'attachment; filename="{name}.ipynb"'})

    @app.post("/api/runs/import", status_code=201)
    def import_run_zip(file: UploadFile = File(...)):
        """Add a run folder zipped on another machine (the Colab notebook's download) to runs/."""
        import shutil
        import tempfile

        from studio.plugins.compute.remote import RunImportError, import_run

        if not (file.filename or "").lower().endswith(".zip"):
            raise HTTPException(422, {"message": "choose the .zip file the notebook downloaded"})
        with tempfile.TemporaryDirectory(dir=backend.home / ".studio") as tmp:
            archive = Path(tmp) / "run.zip"
            with archive.open("wb") as f:
                shutil.copyfileobj(file.file, f, 1024 * 1024)
            try:
                run_dir = import_run(archive, backend.home / "runs", backend.registry_dir)
            except RunImportError as e:
                raise HTTPException(422, {"message": str(e)}) from None
        return run_view(run_dir.name, run_dir, backend.store, detail=True)

    @app.get("/api/runs/{run_id}/logs")
    def run_logs(run_id: str, tail: int = Query(200, ge=1, le=5000)):
        run_dir = backend.run_dir(run_id)
        return {"lines": log_tail(run_dir / "train.log", tail)}

    @app.get("/api/runs/{run_id}/metrics")
    def run_metrics(run_id: str, since: int = Query(0, ge=0)):
        """Rows of metrics.jsonl (loss per step, validation loss per epoch); pass `next` back as `since`."""
        rows, nxt = read_metrics(backend.run_dir(run_id), since)
        return {"rows": rows, "next": nxt}

    @app.get("/api/runs/{run_id}/eval")
    def run_eval(run_id: str):
        ev = read_json(backend.run_dir(run_id) / "eval.json")
        if ev is None:
            raise HTTPException(404, {"message": "no scores yet: the run hasn't finished"})
        return ev

    @app.get("/api/runs/{run_id}/events")
    async def run_events(run_id: str, request: Request):
        """Live progress as Server-Sent Events: `status` (status + progress) when it changes, new `metrics` rows,
        new `log` lines, and `end` once the run is no longer queued or running."""
        run_dir = backend.run_dir(run_id)
        log_path = run_dir / "train.log"
        interval = settings.event_interval

        async def stream():
            m_off = 0
            size = log_path.stat().st_size if log_path.exists() else 0
            l_off = max(0, size - 64_000)
            skip_partial = l_off > 0
            last, last_sent = None, time.monotonic()
            while True:
                if await request.is_disconnected():
                    return
                view = await run_in_threadpool(run_view, run_id, run_dir, backend.store)
                snap = {k: view[k] for k in ("status", "note", "progress", "eval", "error", "can_stop", "can_resume")}
                chunks = []
                if snap != last:
                    chunks.append(_sse("status", snap))
                    last = snap
                rows, m_off = read_metrics(run_dir, m_off)
                if rows:
                    chunks.append(_sse("metrics", rows))
                lines, l_off = read_log(log_path, l_off)
                if skip_partial and lines:
                    lines, skip_partial = lines[1:], False
                if lines:
                    chunks.append(_sse("log", lines))
                if chunks:
                    last_sent = time.monotonic()
                    yield "".join(chunks)
                elif time.monotonic() - last_sent > 15:
                    last_sent = time.monotonic()
                    yield ": keep-alive\n\n"
                if view["status"] not in ("queued", "running", "stopping"):
                    yield _sse("end", {"status": view["status"]})
                    return
                await asyncio.sleep(interval)

        return StreamingResponse(stream(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    @app.get("/api/compare")
    def compare_runs(ids: str = Query(..., description="comma-separated run ids")):
        wanted = [i for i in ids.split(",") if i]
        if len(wanted) < 2:
            raise HTTPException(422, {"message": "pick at least two runs to compare"})
        dirs = backend.run_dirs()
        missing = [i for i in wanted if i not in dirs]
        if missing:
            raise HTTPException(404, {"message": f"no runs {missing}"})
        return compare([run_view(i, dirs[i], backend.store) for i in wanted])

    # ------------------------------------------------------------------ export
    @app.post("/api/runs/{run_id}/export", status_code=202)
    def export_run(run_id: str, body: ExportBody):
        """Queue an export of a finished run. Models that aren't green need accept_license (CLAUDE.md D3)."""
        from studio.plugins.frameworks import PluginNotAvailable, load_framework

        run_dir = backend.run_dir(run_id)
        info = read_json(run_dir / "run.json") or {}
        if info.get("status") != "finished":
            raise HTTPException(409, {"message": "only finished runs can be exported"})
        plugin = backend.registry.plugin((info.get("model") or {}).get("plugin") or "")
        try:
            formats = load_framework(plugin).export_formats(info.get("task")) if plugin else []
        except PluginNotAvailable:
            formats = []
        if body.format not in formats:
            raise HTTPException(422, {"message": f"this model can't be exported to '{body.format}'",
                                      "formats": formats})
        lic = info.get("license_class") or "grey"
        if needs_export_confirmation(lic) and not body.accept_license:
            raise HTTPException(409, {
                "message": f'This model is "{DESCRIPTION.get(lic, lic)}". Confirm that you accept the license terms '
                           "of its model and dataset (see LICENSE-NOTE.txt) to export it.",
                "needs_confirmation": True, "license_class": lic,
                "license_note": (run_dir / "LICENSE-NOTE.txt").read_text(encoding="utf-8")
                if (run_dir / "LICENSE-NOTE.txt").exists() else None,
            })
        job = backend.store.add("export", run_id, run_dir, backend.local_compute(),
                                {"format": body.format, "accept_license": body.accept_license},
                                log_path=run_dir / f"export-{body.format}.log")
        return job_view(job.id)

    # ------------------------------------------------------------------ jobs
    def job_view(job_id: int) -> dict[str, Any]:
        job = backend.store.get(job_id)
        if job is None:
            raise HTTPException(404, {"message": f"no job {job_id}"})
        out = job.to_json()
        out["log"] = log_tail(job.log_path, 40)
        if job.kind == "export" and job.status == "finished":
            folder = job.run_dir / "export" / job.args["format"]
            meta = read_json(folder / "studio-onnx.json")
            out["result"] = {"folder": str(folder), "meta": meta}
        out.update(job_extras(job))
        return out

    @app.get("/api/jobs")
    def jobs(status: str | None = None, run_id: str | None = None, kind: str | None = None,
             limit: int = Query(100, ge=1, le=1000)):
        rows = backend.store.list(status=tuple(status.split(",")) if status else None, run_id=run_id,
                                  kind=tuple(kind.split(",")) if kind else None, limit=limit)
        return [r.to_json() for r in reversed(rows)]

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: int):
        return job_view(job_id)

    @app.post("/api/jobs/{job_id}/stop")
    def stop_job(job_id: int, force: bool = False):
        job = backend.store.get(job_id)
        if job is None:
            raise HTTPException(404, {"message": f"no job {job_id}"})
        if not job.active:
            raise HTTPException(409, {"message": f"job {job_id} is already {job.status}"})
        backend.worker.stop(job_id, force=force)
        return job_view(job_id)

    add_media_routes(app, backend, job_view)
    add_feedback_routes(app, backend, job_view)
    add_dataset_builder_routes(app, backend)

    # ------------------------------------------------------------------ the app's screens (last: catch-all)
    add_ui_routes(app, Path(settings.ui_dir) if settings.ui_dir else default_ui_dir())
    return app
