"""Finding and loading a trained model, running it on files (`studio predict`) and exporting it (`studio export`).

A model can be given as:
  - a run folder made by `studio train` (runs/<name>-<date>-<time>/), or its model/ folder: runs with PyTorch
  - an ONNX bundle made by `studio export` (a folder with studio-onnx.json): runs with ONNX Runtime
"""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from studio.core.licenses import DESCRIPTION, needs_export_confirmation
from studio.core.registry import Registry, load_registry
from studio.inference.base import Detector
from studio.inference.onnx_detector import META_FILE


class ModelNotFound(ValueError):
    pass


class LicenseConfirmationNeeded(RuntimeError):
    """Exporting a model whose license class isn't green needs an explicit "I understand" (CLAUDE.md D3)."""


@dataclass
class LoadedModel:
    detector: Detector
    kind: str                       # "run" | "onnx"
    path: Path                      # the run folder or the bundle folder
    task: str
    license_class: str
    alert_classes: list[str] | None


def locate(path: str | Path) -> tuple[str, Path]:
    """("run", run folder) or ("onnx", bundle folder) for whatever the user pointed at."""
    p = Path(path)
    if (p / META_FILE).is_file():
        return "onnx", p
    if p.name == "model" and (p.parent / "run.json").is_file():
        p = p.parent
    if (p / "run.json").is_file():
        if not (p / "model" / "config.json").is_file():
            raise ModelNotFound(f"{p}: this run has no trained model yet (did it finish? see run.json)")
        return "run", p
    if not p.exists():
        raise ModelNotFound(f"{p}: not found")
    raise ModelNotFound(f"{p}: not a run folder (runs/<name>-<date>-<time>) or an ONNX bundle (export/onnx)")


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _run_alert_classes(info: dict[str, Any], registry: Registry | None) -> list[str] | None:
    if "alert_classes" in info:
        return info["alert_classes"]
    ds = (info.get("dataset") or {}).get("id")  # runs trained before run.json recorded it
    if ds:
        try:
            entry = (registry or load_registry()).dataset(ds)
        except Exception:
            entry = None
        if entry is not None:
            return entry.alert_classes
    return None


def _framework(info: dict[str, Any], registry: Registry | None):
    from studio.plugins.frameworks import PluginNotAvailable, load_framework

    reg = registry or load_registry()
    plugin_id = (info.get("model") or {}).get("plugin")
    entry = reg.plugin(plugin_id) if plugin_id else None
    if entry is None:
        raise PluginNotAvailable(f"plug-in '{plugin_id}' (from run.json) isn't in the registry")
    return load_framework(entry)


def run_data_root(run_dir: Path) -> Path:
    """The dataset folder a run trained on, from its run.json (relative paths start from the current folder).
    Accepts either slash, so a run made on Windows still works on macOS and Linux."""
    info = _read_json(Path(run_dir) / "run.json")
    path = (info.get("dataset") or {}).get("path")
    if not path:
        raise ModelNotFound(f"{run_dir}: run.json doesn't say which dataset the run used; pass --data")
    return Path(str(path).replace("\\", "/"))


def load_model(path: str | Path, device: str = "auto", registry: Registry | None = None) -> LoadedModel:
    kind, where = locate(path)
    if kind == "onnx":
        from studio.inference.onnx_detector import OnnxDetector

        det = OnnxDetector(where)
        meta = det.meta
        return LoadedModel(det, kind, where, meta.get("task", "detection"), meta.get("license_class", "grey"),
                           meta.get("alert_classes"))

    from studio.runner.device import resolve_device

    info = _read_json(where / "run.json")
    task = info.get("task", "detection")
    det = _framework(info, registry).detector(where / "model", task, resolve_device(device))
    return LoadedModel(det, kind, where, task, info.get("license_class", "grey"), _run_alert_classes(info, registry))


def predict(model: LoadedModel, input_path: str | Path, out_dir: str | Path | None = None, threshold: float = 0.5,
            checks_per_second: float = 5.0, window: int = 10, min_hits: int = 5,
            alert_classes: list[str] | None = None, progress: bool = True,
            log: Callable[[str], None] = print) -> tuple[str, Path, dict[str, Any]]:
    """Run on an image, a folder of images or a video. Returns (what, output folder, summary)."""
    from studio.inference import media

    if model.task != "detection":
        raise NotImplementedError(f"`studio predict` supports detection models so far, not '{model.task}'.")
    src = Path(input_path)
    if not src.exists():
        raise FileNotFoundError(f"{src}: not found")
    alert = alert_classes if alert_classes is not None else model.alert_classes
    unknown = sorted(set(alert or []) - set(model.detector.labels))
    if unknown:
        raise ValueError(f"alert classes {unknown} aren't classes of this model {model.detector.labels}")
    alert_set = set(alert) if alert else None

    if out_dir is None:
        base = model.path / "predictions" if model.kind == "run" else Path("predictions")
        out_dir = base / f"{src.stem}-{datetime.now():%Y%m%d-%H%M%S}"
    out = Path(out_dir)

    if src.is_dir():
        images = media.list_images(src)
        if not images:
            raise ValueError(f"{src}: no images found ({', '.join(sorted(media.IMAGE_EXTENSIONS))})")
        return "images", out, media.predict_images(model.detector, images, out, threshold, alert_set)
    ext = src.suffix.lower()
    if ext in media.IMAGE_EXTENSIONS:
        return "images", out, media.predict_images(model.detector, [src], out, threshold, alert_set)
    if ext in media.VIDEO_EXTENSIONS:
        return "video", out, media.predict_video(model.detector, src, out, threshold, checks_per_second, window,
                                                  min_hits, alert_set, progress, log)
    raise ValueError(f"{src}: unsupported file type '{ext}'. Images: {sorted(media.IMAGE_EXTENSIONS)}; "
                     f"videos: {sorted(media.VIDEO_EXTENSIONS)}")


BUNDLE_README = """{title}

Exported by Training Studio from run {run} on {created}.
License class: {license_class} ({license_desc}). See LICENSE-NOTE.txt before shipping it.

Files
  model.onnx         input  pixel_values  float32 (batch, 3, {h}, {w})
                     output logits        float32 (batch, {top_k}, {n_classes})   sigmoid -> class scores
                            pred_boxes    float32 (batch, {top_k}, 4)             cx, cy, w, h relative to the image
  studio-onnx.json   labels, input size, preprocessing, alert classes, license

Preprocessing: RGB image, resized to {w}x{h} (bilinear), pixel values x {rescale}{normalize}, channels first.
Post-processing: sigmoid on logits, take the top {top_k} (query, class) pairs, keep scores above your threshold,
convert boxes to pixels of the original image.

Run it with Training Studio (no PyTorch needed):
  studio predict <this folder> --input video.mp4

Or in your own code: studio/inference/onnx_detector.py (numpy + Pillow + onnxruntime) does all of the above.
"""


def export_model(run_path: str | Path, fmt: str = "onnx", out_dir: str | Path | None = None,
                 accept_license: bool = False, registry: Registry | None = None,
                 log: Callable[[str], None] = print) -> tuple[Path, dict[str, Any]]:
    """Export a trained run. Raises LicenseConfirmationNeeded for a non-green model unless accept_license."""
    kind, run_dir = locate(run_path)
    if kind != "run":
        raise ModelNotFound(f"{run_dir} is already an export; give the run folder it came from")
    info = _read_json(run_dir / "run.json")
    lic = info.get("license_class", "grey")
    if needs_export_confirmation(lic) and not accept_license:
        note = (run_dir / "LICENSE-NOTE.txt").read_text(encoding="utf-8") if (run_dir / "LICENSE-NOTE.txt").exists() else ""
        raise LicenseConfirmationNeeded(
            f"This model's license class is {lic} ({DESCRIPTION.get(lic, lic)}).\n{note}\n"
            "Export it only if you understand and accept those terms: add --accept-license.")

    task = info.get("task", "detection")
    fw = _framework(info, registry)
    formats = fw.export_formats(task)
    if fmt not in formats:
        raise NotImplementedError(f"can't export '{task}' models from this plug-in to '{fmt}'; available: {formats}")

    out = Path(out_dir) if out_dir else run_dir / "export" / fmt
    if out.exists() and any(out.iterdir()):
        if not (out / META_FILE).is_file():
            raise FileExistsError(f"{out} isn't empty and isn't an earlier export; pick an empty or new folder")
        shutil.rmtree(out)  # an earlier export of the same kind: rewritten whole, never mixed
    log(f"Exporting {run_dir.name} to {fmt} ...")
    meta = fw.export(run_dir / "model", task, fmt, out, log)

    model_cfg = _read_json(run_dir / "model" / "config.json")
    labels = [model_cfg["id2label"][str(i)] for i in range(len(model_cfg["id2label"]))]
    meta = {
        "format_version": 1,
        "format": fmt,
        "task": task,
        "labels": labels,
        "alert_classes": _run_alert_classes(info, registry),
        **meta,
        "license_class": lic,
        "license_confirmed": bool(needs_export_confirmation(lic) and accept_license),
        "model": info.get("model"),
        "dataset": {k: (info.get("dataset") or {}).get(k) for k in ("id", "license")},
        "source_run": run_dir.name,
        "eval": info.get("eval"),
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    (out / META_FILE).write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    if (run_dir / "LICENSE-NOTE.txt").exists():
        shutil.copy2(run_dir / "LICENSE-NOTE.txt", out / "LICENSE-NOTE.txt")
    norm = meta.get("normalize")
    (out / "README.txt").write_text(BUNDLE_README.format(
        title=f"{info.get('name', run_dir.name)}: {task} model ({', '.join(labels)})",
        run=run_dir.name, created=meta["created"], license_class=lic, license_desc=DESCRIPTION.get(lic, lic),
        h=meta["image_size"][0], w=meta["image_size"][1], top_k=meta["top_k"], n_classes=len(labels),
        rescale=f"{meta['rescale_factor']:.6g}",
        normalize=f", then (x - {norm['mean']}) / {norm['std']}" if norm else " (no mean/std normalization)",
    ), encoding="utf-8")
    return out, meta
