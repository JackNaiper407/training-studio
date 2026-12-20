"""Routes for files: dataset images and samples (Data screen), a run's test images and mistake analysis (Evaluate),
uploads and their predictions (Try it) and export downloads (Export).

Every file is served only from inside the folder it belongs to (a dataset split, a job's output folder),
so a crafted name like ../../secret can't read anything else.
"""

from __future__ import annotations

import re
import shutil
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel

from studio.backend.runs import read_json
from studio.inference.base import TRY_MEDIA
from studio.backend.worker import log_tail
from studio.core.licenses import DESCRIPTION, needs_export_confirmation

MAX_UPLOAD_BYTES = 4 * 1024**3          # 4 GB: long CCTV recordings are big
SAMPLE_LIMIT = 60
STEM_CHARS = 24                         # upload names are cut to this (see start_predict)


class PathBody(BaseModel):
    path: str
    format: str | None = None      # None: detect it


class AnalyzeBody(BaseModel):
    split: str = "test"
    conf: float = 0.5


def _norm(path: str | Path) -> Path:
    """A path from run.json or the registry, whichever slash it was written with."""
    return Path(str(path).replace("\\", "/"))


def serve_inside(base: Path, rel: str) -> FileResponse:
    """A file under `base`, or 404. Refuses anything that resolves outside `base`."""
    base = base.resolve()
    f = (base / rel).resolve()
    if not f.is_relative_to(base) or not f.is_file():
        raise HTTPException(404, {"message": f"no file '{rel}'"})
    return FileResponse(f, headers={"Cache-Control": "no-cache"})


def _split_folder(root: Path, split: str, fmt: str = "COCO JSON") -> Path:
    """The folder holding a split's images (for COCO: next to its annotation file)."""
    from studio.data import DataError, reader
    from studio.data.coco import SPLIT_FOLDERS

    if split not in SPLIT_FOLDERS:
        raise HTTPException(422, {"message": f"split must be one of {list(SPLIT_FOLDERS)}"})
    try:
        found = reader(fmt).find_split(root, split)
    except DataError as e:
        raise HTTPException(422, {"message": e.problems[0]}) from None
    if found is None:
        raise HTTPException(404, {"message": f"no '{split}' split in {root}"})
    return found if found.is_dir() else found.parent


def samples(root: Path, split: str, limit: int, offset: int, label: str | None, fmt: str = "COCO JSON"
            ) -> dict[str, Any]:
    """Images of a split with their boxes (COCO) or class (folder per class), for the Data screen's preview."""
    from studio.data import DataError, reader

    try:
        s = reader(fmt).load_split(root, split)
    except DataError as e:
        raise HTTPException(422, {"message": f"can't read the {split} split", "problems": e.problems}) from None
    if fmt == "Folder per class":
        rows = [{"file": rel, "width": None, "height": None, "boxes": [], "label": cls}
                for rel, cls in s.items if not label or cls == label]
        return {"split": split, "total": len(rows), "offset": offset, "classes": s.classes,
                "images": rows[offset:offset + limit]}
    used = {a["category_id"] for anns in s.annotations.values() for a in anns}
    names = {c["id"]: c["name"] for c in s.categories if c["id"] in used}
    rows = []
    for img in s.images:
        boxes = [{"label": names[a["category_id"]],
                  "box": [a["bbox"][0], a["bbox"][1], a["bbox"][0] + a["bbox"][2], a["bbox"][1] + a["bbox"][3]]}
                 for a in s.annotations.get(img["id"], []) if a["category_id"] in names]
        if label and not any(b["label"] == label for b in boxes):
            continue
        rows.append({"file": img["file_name"], "width": img.get("width"), "height": img.get("height"),
                     "boxes": boxes})
    return {"split": split, "total": len(rows), "offset": offset, "classes": sorted(set(names.values())),
            "images": rows[offset:offset + limit]}


def check_folder(path: Path, shown: str, fmt: str | None = None) -> dict[str, Any]:
    from studio.data import DataError, summarize

    try:
        s = summarize(path, fmt)
    except DataError as e:
        raise HTTPException(422, {"message": f"{shown} can't be used", "problems": e.problems}) from None
    return {"path": shown, "format": s.format, "splits": s.splits, "classes": s.classes, "ignored_categories": s.dropped_categories,
            "warnings": s.warnings}


def predict_result(job) -> dict[str, Any] | None:
    """What a finished predict job found: detections.json (images), classifications.json (class guesses) or
    <name>-segments.json (video)."""
    out = Path(job.args["out"])
    cls = read_json(out / "classifications.json")
    if cls is not None:
        for img in cls.get("images", []):
            img["file"] = Path(img["file"]).name
        return {"what": "classes", "summary": cls}
    det = read_json(out / "detections.json")
    if det is not None:
        for img in det.get("images", []):
            img["file"] = Path(img["file"]).name
        return {"what": "images", "summary": det}
    seg = next(iter(sorted(out.glob("*-segments.json"))), None)
    if seg is not None:
        data = read_json(seg) or {}
        data["input"] = Path(data.get("input", "")).name
        return {"what": "video", "summary": data}
    return None


def add_media_routes(app: FastAPI, backend, job_view: Callable[[int], dict[str, Any]]) -> None:
    home = backend.home

    def dataset_format(dataset_id: str) -> str:
        d = backend.registry.dataset(dataset_id)
        return d.format if d else "COCO JSON"

    def dataset_root(dataset_id: str) -> Path:
        d = backend.registry.dataset(dataset_id)
        if d is None:
            raise HTTPException(404, {"message": f"no dataset '{dataset_id}'"})
        if not d.path:
            raise HTTPException(422, {"message": f"dataset '{dataset_id}' has no files on this machine (no path)"})
        root = home / _norm(d.path)
        if not root.is_dir():
            raise HTTPException(404, {"message": f"folder not found: {d.path}"})
        return root

    def finished_run(run_id: str) -> tuple[Path, dict[str, Any]]:
        run_dir = backend.run_dir(run_id)
        info = read_json(run_dir / "run.json") or {}
        if info.get("status") != "finished" or not (run_dir / "model").is_dir():
            raise HTTPException(409, {"message": "this needs a finished run with a trained model"})
        return run_dir, info

    def run_data(run_id: str) -> tuple[Path, str]:
        """The dataset folder a run trained on, and its format."""
        from studio.data import detect_format

        info = read_json(backend.run_dir(run_id) / "run.json") or {}
        ds = info.get("dataset") or {}
        if not ds.get("path"):
            raise HTTPException(404, {"message": "run.json doesn't say which dataset this run used"})
        root = home / _norm(ds["path"])
        return root, ds.get("format") or detect_format(root) or "COCO JSON"   # runs from before run.json had it

    # ------------------------------------------------------------------ Data screen
    @app.get("/api/datasets/{dataset_id}/samples")
    def dataset_samples(dataset_id: str, split: str = "train", limit: int = Query(24, ge=1, le=SAMPLE_LIMIT),
                        offset: int = Query(0, ge=0), label: str | None = None):
        root, fmt = dataset_root(dataset_id), dataset_format(dataset_id)
        _split_folder(root, split, fmt)
        return samples(root, split, limit, offset, label, fmt)

    @app.get("/api/datasets/{dataset_id}/image")
    def dataset_image(dataset_id: str, split: str, file: str):
        return serve_inside(_split_folder(dataset_root(dataset_id), split, dataset_format(dataset_id)), file)

    @app.post("/api/data/check")
    def data_check(body: PathBody):
        """Check any folder before adding it as a dataset (the import form). Relative paths start from home."""
        path = home / _norm(body.path.strip())
        if not path.is_dir():
            raise HTTPException(422, {"message": f"folder not found: {body.path}",
                                      "problems": [f"relative paths start from {home}"]})
        return check_folder(path, body.path, body.format)

    # ------------------------------------------------------------------ Evaluate screen
    @app.get("/api/runs/{run_id}/image")
    def run_image(run_id: str, split: str, file: str):
        root, fmt = run_data(run_id)
        return serve_inside(_split_folder(root, split, fmt), file)

    @app.get("/api/runs/{run_id}/analysis")
    def run_analysis(run_id: str):
        run_dir = backend.run_dir(run_id)
        data = read_json(run_dir / "analysis.json")
        if data is None:
            jobs = backend.store.list(run_id=run_id, kind=("analyze",))
            raise HTTPException(404, {"message": "no analysis yet", "job": jobs[-1].to_json() if jobs else None})
        return data

    @app.post("/api/runs/{run_id}/analysis", status_code=202)
    def start_analysis(run_id: str, body: AnalyzeBody | None = None):
        """Run the model over the test images to find its mistakes (a short job, next to any training)."""
        body = body or AnalyzeBody()
        run_dir, info = finished_run(run_id)
        if info.get("task") not in TRY_MEDIA:
            raise HTTPException(422, {"message": f"mistake analysis supports {' and '.join(TRY_MEDIA)} runs, not "
                                                 f"'{info.get('task')}'"})
        active = [j for j in backend.store.list(run_id=run_id, kind=("analyze",)) if j.active]
        if active:
            return job_view(active[-1].id)
        job = backend.store.add("analyze", run_id, run_dir, backend.local_compute(),
                                {"split": body.split, "conf": body.conf}, log_path=run_dir / "analyze.log")
        return job_view(job.id)

    # ------------------------------------------------------------------ Try it screen
    @app.post("/api/runs/{run_id}/predict", status_code=202)
    def start_predict(run_id: str, file: UploadFile = File(...), conf: float | None = Form(None, ge=0.01, le=1.0),
                      rate: float = Form(5.0, gt=0, le=60)):
        """Upload an image or a video and run the trained model on it."""
        from studio.inference.media import IMAGE_EXTENSIONS, VIDEO_EXTENSIONS

        run_dir, info = finished_run(run_id)
        media_ok = TRY_MEDIA.get(info.get("task"))
        if not media_ok:
            raise HTTPException(422, {"message": f"Try it supports {' and '.join(TRY_MEDIA)} runs, "
                                                 f"not '{info.get('task')}'"})
        name = Path(file.filename or "upload").name
        ext = Path(name).suffix.lower()
        allowed = {"image": IMAGE_EXTENSIONS, "video": VIDEO_EXTENSIONS}
        if not any(ext in allowed[m] for m in media_ok):
            raise HTTPException(422, {"message": f"'{ext or name}' isn't a supported {' or '.join(media_ok)} for this "
                                                 f"{info.get('task')} model",
                                      "problems": [f"{m}s: {' '.join(sorted(allowed[m]))}" for m in media_ok]})
        # Short: Windows refuses paths over 260 characters, and Roboflow-style names are long. The original
        # name is kept in the job for display.
        stem = re.sub(r"[^A-Za-z0-9_.-]+", "-", Path(name).stem)[:STEM_CHARS].strip("-.") or "upload"
        out = run_dir / "predictions" / f"{stem}-{datetime.now():%Y%m%d-%H%M%S}"
        n = 1
        while out.exists():
            n += 1
            out = out.with_name(f"{stem}-{datetime.now():%Y%m%d-%H%M%S}-{n}")
        target = out / "input" / f"{stem}{ext}"
        target.parent.mkdir(parents=True)
        size = 0
        with target.open("wb") as f:
            while chunk := file.file.read(1024 * 1024):
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    f.close()
                    shutil.rmtree(out, ignore_errors=True)
                    raise HTTPException(413, {"message": f"the file is larger than {MAX_UPLOAD_BYTES // 1024**3} GB"})
                f.write(chunk)
        kind = "video" if ext in VIDEO_EXTENSIONS else "image"
        job = backend.store.add("predict", run_id, run_dir, backend.local_compute(),
                                {"input": str(target), "out": str(out), "conf": conf, "rate": rate, "media": kind,
                                 "name": name, "size": size}, log_path=out / "predict.log")
        return job_view(job.id)

    @app.get("/api/runs/{run_id}/predictions")
    def run_predictions(run_id: str, limit: int = Query(20, ge=1, le=200)):
        backend.run_dir(run_id)
        jobs = backend.store.list(run_id=run_id, kind=("predict",))
        return [job_view(j.id) for j in reversed(jobs[-limit:])]

    @app.get("/api/jobs/{job_id}/files/{name:path}")
    def job_file(job_id: int, name: str):
        """A file a job wrote: a prediction's annotated image or video, its input, an export's files."""
        job = backend.store.get(job_id)
        if job is None:
            raise HTTPException(404, {"message": f"no job {job_id}"})
        if job.kind == "predict":
            base = Path(job.args["out"])
        elif job.kind == "export":
            base = job.run_dir / "export" / job.args["format"]
        else:
            raise HTTPException(404, {"message": f"a {job.kind} job has no files to download"})
        return serve_inside(base, name)

    # ------------------------------------------------------------------ Export screen
    @app.get("/api/runs/{run_id}/export")
    def export_info(run_id: str):
        """What the Export screen shows before you export: formats, license check, earlier exports, CLI."""
        from studio.backend.runs import exports_of
        from studio.plugins.frameworks import PluginNotAvailable, load_framework

        run_dir = backend.run_dir(run_id)
        info = read_json(run_dir / "run.json") or {}
        plugin = backend.registry.plugin((info.get("model") or {}).get("plugin") or "")
        try:
            formats = load_framework(plugin).export_formats(info.get("task")) if plugin else []
        except PluginNotAvailable:
            formats = []
        lic = info.get("license_class") or "grey"
        note = run_dir / "LICENSE-NOTE.txt"
        jobs = backend.store.list(run_id=run_id, kind=("export",))
        return {
            "run": run_id, "status": info.get("status"), "task": info.get("task"), "formats": formats,
            "license_class": lic, "license": DESCRIPTION.get(lic, lic),
            "needs_confirmation": needs_export_confirmation(lic),
            "license_note": note.read_text(encoding="utf-8") if note.exists() else None,
            "exports": exports_of(run_dir),
            "jobs": [job_view(j.id) for j in reversed(jobs[-10:])],
            "cli": {f: f"studio export {run_dir.relative_to(home).as_posix() if run_dir.is_relative_to(home) else run_dir}"
                       f" --format {f}" + (" --accept-license" if needs_export_confirmation(lic) else "")
                    for f in formats},
        }

    @app.get("/api/runs/{run_id}/exports/{fmt}/download")
    def export_download(run_id: str, fmt: str):
        """The export bundle as one zip file."""
        run_dir = backend.run_dir(run_id)
        if not re.fullmatch(r"[a-z0-9_-]+", fmt):
            raise HTTPException(404, {"message": f"no '{fmt}' export"})
        folder = run_dir / "export" / fmt
        if not (folder / "studio-onnx.json").is_file():
            raise HTTPException(404, {"message": f"this run has no {fmt} export yet"})
        cache = home / ".studio" / "downloads"
        cache.mkdir(parents=True, exist_ok=True)
        zpath = cache / f"{run_id}-{fmt}.zip"
        newest = max(f.stat().st_mtime for f in folder.rglob("*") if f.is_file())
        if not zpath.exists() or zpath.stat().st_mtime < newest:
            tmp = zpath.with_suffix(".tmp")
            with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
                for f in sorted(folder.rglob("*")):
                    if f.is_file():
                        z.write(f, f"{run_id}-{fmt}/{f.relative_to(folder).as_posix()}")
            tmp.replace(zpath)
        return FileResponse(zpath, media_type="application/zip", filename=zpath.name)


def job_extras(job) -> dict[str, Any]:
    """Extra fields of a job view for the kinds this module adds."""
    out: dict[str, Any] = {}
    if job.kind == "predict":
        out["input"] = {"name": job.args.get("name"), "media": job.args.get("media"), "size": job.args.get("size"),
                        "file": "input/" + Path(job.args["input"]).name}
        out["conf"] = job.args.get("conf")
        tail = log_tail(job.log_path, 5)
        out["last_line"] = next((line for line in reversed(tail) if line.strip()), None)
        if job.status == "finished":
            out["result"] = predict_result(job)
    elif job.kind in ("analyze", "videotest"):
        tail = log_tail(job.log_path, 5)
        out["last_line"] = next((line for line in reversed(tail) if line.strip()), None)
    return out
