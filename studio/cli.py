"""`studio` command line.

    studio check                      this machine's training device + a quick PyTorch test
    studio registry check [--path D]  validate registry/*.json
    studio config check FILE          validate a run config against the registry and show the result
    studio data check FOLDER          check a dataset folder (COCO JSON or folder per class)
    studio train FILE                 train + evaluate a run config on this machine
    studio train --resume RUN_FOLDER  continue a run that stopped partway (power cut, crash, Ctrl+C)
    studio predict MODEL --input F    run a trained model on an image, a folder of images or a video
    studio evaluate RUN               where a trained model goes wrong on the test split (analysis.json)
    studio export RUN --format onnx   export a trained model for deployment (license-checked)
    studio serve [--open]             start the app and its backend (http://127.0.0.1:8765, this machine only)
    studio colab FILE [-o NB]         write a Colab notebook that trains a run config (you run it in Colab)
    studio import-run ZIP             add a run folder zipped elsewhere (e.g. by the Colab notebook) to runs/
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from studio.core.config import ConfigError, load_run_config, resolve_run
from studio.core.licenses import DESCRIPTION
from studio.core.registry import RegistryError, load_registry


def _print_problems(title: str, problems: list[str]) -> int:
    print(f"{title} ({len(problems)} problem{'s' if len(problems) != 1 else ''}):", file=sys.stderr)
    for p in problems:
        print(f"  - {p}", file=sys.stderr)
    return 1


def cmd_check(_: argparse.Namespace) -> int:
    from studio.runner.check import main as check_main  # imports torch, so only load when asked

    return check_main()


def cmd_registry_check(args: argparse.Namespace) -> int:
    try:
        reg = load_registry(args.path)
    except RegistryError as e:
        return _print_problems("Registry is invalid", e.problems)
    print("Registry OK")
    for name in ("tasks", "plugins", "models", "adapters", "compute", "datasets", "projects", "gpus"):
        print(f"  {name:<9}: {len(getattr(reg, name))}")
    return 0


def cmd_config_check(args: argparse.Namespace) -> int:
    try:
        reg = load_registry(args.registry)
    except RegistryError as e:
        return _print_problems("Registry is invalid", e.problems)
    try:
        run = resolve_run(load_run_config(args.file), reg)
    except ConfigError as e:
        return _print_problems(f"{args.file} is invalid", e.problems)

    print(f"{args.file}: OK")
    print(f"  task     : {run.task.name}")
    print(f"  model    : {run.model.name} ({run.model.ref}) · {run.model.license}")
    print(f"  plug-in  : {run.plugin.name}")
    print(f"  dataset  : {run.dataset.name} · {run.dataset.format} · {run.dataset.license}")
    print(f"  data path: {run.dataset.path or '(not set)'}")
    print(f"  compute  : {run.compute.name} · device {run.config.device}")
    print(f"  license  : {run.license_class} ({DESCRIPTION[run.license_class]})"
          + ("; export needs confirmation" if run.needs_export_confirmation else ""))
    print(f"  preset   : {run.config.preset}")
    print("  settings : " + ", ".join(f"{k}={v}" for k, v in run.settings.items()))
    if run.config.subset is not None:
        s = run.config.subset
        print(f"  subset   : {s} training images" if isinstance(s, int) else f"  subset   : {s:.0%} of the training images")
    if run.bake_off:
        print("  bake-off : " + ", ".join(m.name for m in run.bake_off))
    for w in run.warnings:
        print(f"  ! {w}")
    return 0


def cmd_data_check(args: argparse.Namespace) -> int:
    from studio.data import DataError, summarize

    try:
        d = summarize(args.folder, args.format)
    except DataError as e:
        return _print_problems(f"{args.folder} can't be used", e.problems)
    print(f"{args.folder}: OK ({d.format})")
    unit = "boxes" if d.format == "COCO JSON" else "images"
    for name, v in d.splits.items():
        extra = f", {v['boxes']:>6} boxes, {v['empty']:>5} with no boxes" if "boxes" in v else ""
        print(f"  {name:<6}: {v['images']:>6} images{extra}")
    print("  classes: " + ", ".join(f"{k} ({v} {unit} in train)" for k, v in d.classes.items()))
    if d.dropped_categories:
        print(f"  ignored: {d.dropped_categories} (categories with no boxes, e.g. Roboflow's parent category)")
    for w in d.warnings:
        print(f"  ! {w}")
    return 0


def cmd_data_build(args: argparse.Namespace) -> int:
    import json

    from pydantic import ValidationError

    from studio.core.registry import RegistryError, default_registry_dir, load_registry
    from studio.data.builder import Recipe, build_and_register, plan, resolve_sources
    from studio.data.coco import DataError

    try:
        recipe = Recipe.model_validate(json.loads(Path(args.recipe).read_text(encoding="utf-8")))
    except (OSError, ValueError, ValidationError) as e:
        return _print_problems("Can't read the recipe", [str(e)])
    home = Path(args.home).resolve() if args.home else Path.cwd()
    registry_dir = Path(args.registry) if args.registry else (home / "registry" if args.home else default_registry_dir())
    try:
        reg = load_registry(registry_dir)
        sources, problems = resolve_sources(recipe, reg, home)
        if problems:
            return _print_problems("Can't use the sources", problems)
        p = plan(recipe, sources)
        for s in p.sources:
            mapped = ", ".join(f"{c} -> {t}" for c, t in s["mapping"].items())
            print(f"{s['label']}: {mapped or 'no boxes (pictures with nothing to find)'}")
        for name, v in p.splits.items():
            boxes = ", ".join(f"{c} {n}" for c, n in v["boxes"].items())
            print(f"  {name:5}: {v['images']} images ({boxes}; {v['empty']} with nothing to find, {v['skipped']} skipped)")
        for w in p.warnings:
            print(f"  ! {w}")
        if p.problems:
            return _print_problems("Can't build it", p.problems)
        if args.dry_run:
            print("Dry run: nothing written.")
            return 0
        entry, _ = build_and_register(recipe, reg, registry_dir, home)
    except (DataError, RegistryError) as e:
        return _print_problems("Can't build it", e.problems)
    print(f"Built data/{recipe.id} ({entry['size']} images, license class {entry['lic']}) and added it to the registry.")
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    from studio.data import DataError
    from studio.plugins.frameworks import PluginNotAvailable
    from studio.runner.train import train

    if (args.file is None) == (args.resume is None):
        return _print_problems("studio train", ["give a run config FILE, or --resume RUN_FOLDER (not both)"])
    what = args.file or args.resume
    try:
        reg = load_registry(args.registry)
        result = train(args.file, reg, resume=args.resume, run_dir=args.run_dir, progress=not args.no_progress)
    except RegistryError as e:
        return _print_problems("Registry is invalid", e.problems)
    except (ConfigError, DataError) as e:
        return _print_problems(f"{what} can't be trained", e.problems)
    except (PluginNotAvailable, RuntimeError) as e:
        return _print_problems(f"{what} can't be trained", [str(e)])
    except KeyboardInterrupt:
        print("\nStopped. Continue later with: studio train --resume <the run folder shown above>", file=sys.stderr)
        return 130

    if result.status == "stopped":
        print(f"\nStopped. Continue later with: studio train --resume {result.run_dir}", file=sys.stderr)
        return 3
    if result.status != "finished":
        print(f"\nRun failed: {result.error}\nDetails: {result.run_dir / 'run.json'}", file=sys.stderr)
        return 1
    e = result.eval or {}
    print(f"\nDone. Scores on the {e.get('split')} split ({e.get('images')} images):")
    for k, v in e.get("metrics", {}).items():
        print(f"  {k:<9}: {'n/a' if v is None else f'{v:.3f}'}")
    for name, m in e.get("per_class", {}).items():
        if "boxes" in m:
            print(f"  - {name:<16} P {_fmt(m['Precision'])}  R {_fmt(m['Recall'])}  mAP50-95 {_fmt(m['mAP50-95'])}"
                  f"  ({m['boxes']} boxes)")
        else:
            print(f"  - {name:<16} P {_fmt(m['Precision'])}  R {_fmt(m['Recall'])}  F1 {_fmt(m['F1'])}"
                  f"  ({m['images']} images)")
    print(f"Saved to: {result.run_dir}")
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    from studio.inference.models import ModelNotFound, load_model, predict
    from studio.plugins.frameworks import PluginNotAvailable

    alert = None
    if args.alert is not None:
        alert = [c.strip() for c in args.alert.split(",") if c.strip()]
    try:
        model = load_model(args.model, args.device)
        print(f"Model : {model.predictor.source}")
        what, out, summary = predict(model, args.input, args.out, args.conf, args.rate, args.window, args.min_hits,
                                     alert, progress=not args.no_progress)
    except (ModelNotFound, PluginNotAvailable, FileNotFoundError, ValueError, NotImplementedError,
            RuntimeError) as e:
        return _print_problems("Can't predict", [str(e)])
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        return 130

    if what == "classes":
        imgs = summary["images"]
        print(f"\n{len(imgs)} image(s):")
        for i in imgs[:20]:
            others = ", ".join(f"{g['label']} {g['score']:.2f}" for g in i["top"][1:3])
            print(f"  {Path(i['file']).name}: {i['label']} {i['score']:.2f}" + (f"   (then {others})" if others else ""))
        if len(imgs) > 20:
            print(f"  ... {len(imgs) - 20} more in classifications.json")
    elif what == "images":
        imgs = summary["images"]
        flagged = sum(1 for i in imgs if i["alert"])
        print(f"\n{len(imgs)} image(s), {flagged} with an alert class ({', '.join(summary['alert_classes'] or ['any'])}):")
        for i in imgs[:20]:
            found = ", ".join(f"{d['label']} {d['score']:.2f}" for d in i["detections"]) or "nothing"
            print(f"  {Path(i['file']).name}: {found}")
        if len(imgs) > 20:
            print(f"  ... {len(imgs) - 20} more in detections.json")
    else:
        v, alerts = summary["video"], summary["alerts"]
        print(f"\nVideo: {v['duration_time']} ({v['frames']} frames, {summary['settings']['frames_checked']} checked)")
        print(f"Alerts ({', '.join(summary['alert_classes'])}): {len(alerts)} segment(s)")
        for s in alerts:
            print(f"  {s['start_time']} -> {s['end_time']}  ({s['duration']:.1f} s, peak score {s['peak_score']:.2f})")
    print(f"Saved to: {out}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    import json

    from studio.data.coco import DataError
    from studio.eval.analysis import analyze
    from studio.inference.models import ModelNotFound, load_model, run_data_root
    from studio.plugins.frameworks import PluginNotAvailable

    try:
        model = load_model(args.run, args.device)
        if model.kind != "run":
            raise ModelNotFound(f"{model.path} is an export; give the run folder it came from")
        if model.task not in ("detection", "classification"):
            raise NotImplementedError(f"`studio evaluate` supports detection and classification models, "
                                      f"not '{model.task}'")
        data_root = Path(args.data) if args.data else run_data_root(model.path)
        print(f"Model : {model.predictor.source}")
        print(f"Data  : {data_root} ({args.split} split)")
        if model.task == "classification":
            from studio.plugins.frameworks.hf.classification import analyze_classifier

            _, result = analyze_classifier(model.predictor, data_root, args.split)
        else:
            result = analyze(model.predictor, data_root, args.split, args.conf, args.iou)
    except (ModelNotFound, PluginNotAvailable, FileNotFoundError, ValueError, NotImplementedError) as e:
        return _print_problems("Can't evaluate", [str(e)])
    except DataError as e:
        return _print_problems("Can't evaluate", e.problems)
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        return 130
    out = model.path / "analysis.json"
    out.write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8")
    t = result["totals"]
    if result.get("task") == "classification":
        print(f"\n{t['images']} images, {t['wrong']} wrong ({t['images'] - t['wrong']} right)")
        print(f"Saved to: {out}")
        return 0
    print(f"\n{t['images']} images, {t['boxes']} boxes; {t['images_with_mistakes']} images with mistakes: "
          f"{t['missed']} missed, {t['false_alarm']} false alarms, {t['wrong_class']} wrong class "
          f"(score >= {args.conf}, IoU >= {args.iou})")
    print(f"Saved to: {out}")
    return 0


def cmd_video_test(args: argparse.Namespace) -> int:
    from studio.inference.models import ModelNotFound
    from studio.plugins.frameworks import PluginNotAvailable
    from studio.runner.video_test import run_video_test

    try:
        result = run_video_test(Path(args.run), Path(args.tests) if args.tests else None, device=args.device,
                                progress=not args.no_progress)
    except (ModelNotFound, PluginNotAvailable, FileNotFoundError, ValueError, NotImplementedError) as e:
        return _print_problems("Can't run the video test", [str(e)])
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        return 130
    t, s = result["current"]["total"], result["current"]["settings"]
    print(f"\nVideo test: {t['videos']} video(s), {t['hours'] * 60:.1f} min")
    print(f"With score >= {s['threshold']}, {s['min_hits']} of {s['window']} checked frames:")
    print(f"  false alarms : {t['false_alarms']} ({t['false_alarms_per_hour']} per hour)")
    print(f"  real moments : {t['caught']} of {t['reference']} caught")
    rec = result.get("recommended")
    if rec:
        print(f"Suggested    : score >= {rec['threshold']}, {rec['min_hits']} of {rec['window']}: {rec['reason']}")
    print(f"Saved to: {Path(args.run) / 'video_test.json'}")
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    from studio.inference.models import LicenseConfirmationNeeded, ModelNotFound, export_model
    from studio.plugins.frameworks import PluginNotAvailable

    try:
        out, meta = export_model(args.run, args.format, args.out, args.accept_license)
    except LicenseConfirmationNeeded as e:
        print(f"Export needs your confirmation.\n\n{e}", file=sys.stderr)
        return 2
    except (ModelNotFound, PluginNotAvailable, NotImplementedError, FileExistsError, RuntimeError) as e:
        return _print_problems("Can't export", [str(e)])
    print(f"Exported: {out}")
    print(f"  input size  : {meta['image_size'][1]}x{meta['image_size'][0]}, classes: {', '.join(meta['labels'])}")
    how = "" if meta.get("check", "exact") == "exact" else f", compared by {meta['check']}"
    print(f"  check       : same outputs as PyTorch (largest difference {meta['max_difference_vs_pytorch']:.1e}{how})")
    print(f"  license     : {meta['license_class']} ({DESCRIPTION.get(meta['license_class'], '')}); see LICENSE-NOTE.txt")
    from studio.inference.base import TRY_MEDIA

    media = TRY_MEDIA.get(meta.get("task", "detection"), ("image",))
    print(f"Try it: studio predict {out} --input <{' or '.join(media)}, or a folder of images>")
    return 0


def cmd_colab(args: argparse.Namespace) -> int:
    import json

    from studio.plugins.compute.colab import colab_notebook

    try:
        cfg = load_run_config(args.config)
        resolve_run(cfg, load_registry(args.registry))
    except (ConfigError, RegistryError) as e:
        return _print_problems("Can't make a notebook for this config", getattr(e, "problems", [str(e)]))
    text = Path(args.config).read_text(encoding="utf-8")
    out = Path(args.out or f"{cfg.name or Path(args.config).stem}.ipynb")
    out.write_text(json.dumps(colab_notebook(text, args.registry), indent=1), encoding="utf-8")
    print(f"Notebook: {out}")
    print("Open it in Colab (colab.research.google.com > File > Upload notebook) and follow its first cell.")
    return 0


def cmd_import_run(args: argparse.Namespace) -> int:
    from studio.plugins.compute.remote import RunImportError, import_run

    try:
        run = import_run(Path(args.archive), Path(args.runs), args.registry, args.name)
    except RunImportError as e:
        return _print_problems("Can't import", [str(e)])
    print(f"Imported: {run}")
    return 0


SHUTDOWN_TOKEN_ENV = "STUDIO_SHUTDOWN_TOKEN"


def cmd_serve(args: argparse.Namespace) -> int:
    import os

    import uvicorn

    from studio.backend.app import BackendSettings, create_app

    server: uvicorn.Server | None = None

    def request_shutdown() -> None:
        if server is not None:
            server.should_exit = True   # uvicorn stops cleanly: the worker checkpoints running trainings

    # The desktop app passes a secret in this variable (not as an argument, which other programs can see).
    token = os.environ.pop(SHUTDOWN_TOKEN_ENV, None) or None
    try:
        app = create_app(BackendSettings(home=Path(args.home), registry_dir=args.registry, host=args.host,
                                         shutdown_token=token, request_shutdown=request_shutdown))
    except RegistryError as e:
        return _print_problems("Registry is invalid", e.problems)
    if args.host not in ("127.0.0.1", "localhost", "::1"):
        print(f"! Listening on {args.host}: anyone who can reach this machine can use the API (it has no login).",
              file=sys.stderr)
    from studio.backend.app import default_ui_dir

    shown = f"[{args.host}]" if ":" in args.host else args.host
    url = f"http://{'127.0.0.1' if args.host in ('0.0.0.0', '::') else shown}:{args.port}/"
    print(f"Training Studio: {url}  (API docs: {url}docs; Ctrl+C to stop)")
    if not (default_ui_dir() / "index.html").is_file():
        print("  The app's screens aren't built yet: run `npm install` and `npm run build` in the ui folder.")
    if args.open:
        import threading
        import webbrowser

        threading.Timer(1.5, webbrowser.open, args=(url,)).start()
    server = uvicorn.Server(uvicorn.Config(app, host=args.host, port=args.port, log_level="warning"))
    if args.exit_with_parent:
        from studio.backend.parent import watch_parent

        watch_parent(args.exit_with_parent, request_shutdown)
    server.run()
    return 0


def _fmt(v) -> str:
    return " n/a" if v is None else f"{v:.2f}"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="studio", description="Training Studio command line")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("check", help="show this machine's training device and test PyTorch").set_defaults(func=cmd_check)

    registry = sub.add_parser("registry", help="registry commands").add_subparsers(dest="action", required=True)
    rc = registry.add_parser("check", help="validate registry/*.json")
    rc.add_argument("--path", help="registry folder (default: the repo's registry/)")
    rc.set_defaults(func=cmd_registry_check)

    config = sub.add_parser("config", help="run config commands").add_subparsers(dest="action", required=True)
    cc = config.add_parser("check", help="validate a run config against the registry")
    cc.add_argument("file", help="path to a run config (YAML)")
    cc.add_argument("--registry", help="registry folder (default: the repo's registry/)")
    cc.set_defaults(func=cmd_config_check)

    data = sub.add_parser("data", help="dataset commands").add_subparsers(dest="action", required=True)
    dc = data.add_parser("check", help="check a dataset folder (train/ valid/ test/)")
    dc.add_argument("folder", help="dataset folder")
    dc.add_argument("--format", help="'COCO JSON' or 'Folder per class' (default: detected)")
    dc.set_defaults(func=cmd_data_check)
    db = data.add_parser("build", help="build a new dataset by merging datasets, with their classes mapped (a recipe)")
    db.add_argument("recipe", help="recipe JSON: {id, name, classes, sources: [{dataset | path, mapping}]}")
    db.add_argument("--dry-run", action="store_true", help="show what it would contain; write nothing")
    db.add_argument("--registry", help="registry folder (default: the project's registry/)")
    db.add_argument("--home", help="project folder: relative paths and data/<id> start here (default: this folder)")
    db.set_defaults(func=cmd_data_build)

    tr = sub.add_parser("train", help="train and evaluate a run config on this machine")
    tr.add_argument("file", nargs="?", help="path to a run config (YAML)")
    tr.add_argument("--resume", metavar="RUN_FOLDER",
                    help="continue a run that stopped partway, from its last complete checkpoint")
    tr.add_argument("--registry", help="registry folder (default: the repo's registry/)")
    tr.add_argument("--run-dir", help="folder for the new run (default: <output_dir>/<name>-<date>-<time>)")
    tr.add_argument("--no-progress", action="store_true", help="no progress bars (for log files)")
    tr.set_defaults(func=cmd_train)

    pr = sub.add_parser("predict", help="run a trained model on an image, a folder of images or a video")
    pr.add_argument("model", help="a run folder (runs/...) or an ONNX bundle folder (.../export/onnx)")
    pr.add_argument("--input", "-i", required=True, help="image, folder of images, or video")
    pr.add_argument("--out", "-o", help="output folder (default: <run>/predictions/<input>-<time>)")
    pr.add_argument("--conf", type=float, default=None,
                    help="minimum score for a detection (default: the model's alert settings, else 0.5)")
    pr.add_argument("--rate", type=float, default=5.0, help="video: frames checked per second (default 5)")
    pr.add_argument("--window", type=int, default=None,
                    help="video: smoothing window, in checked frames (default: the model's alert settings, else 10)")
    pr.add_argument("--min-hits", type=int, default=None,
                    help="video: an alert needs this many hits within the window (default: the model's alert settings, else 5)")
    pr.add_argument("--alert", help="comma-separated classes that raise an alert (default: from the dataset, "
                                    "else all)")
    pr.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"],
                    help="for run folders (default auto)")
    pr.add_argument("--no-progress", action="store_true", help="no progress bar; print a line every 5%% instead")
    pr.set_defaults(func=cmd_predict)

    ev = sub.add_parser("evaluate", help="where a trained model goes wrong: confusion matrix and mistakes per image")
    ev.add_argument("run", help="the run folder (runs/<name>-<date>-<time>)")
    ev.add_argument("--split", default="test", choices=["test", "valid", "train"], help="split to check (default test)")
    ev.add_argument("--data", help="dataset folder (default: the one the run trained on)")
    ev.add_argument("--conf", type=float, default=0.5, help="minimum score for a detection (default 0.5)")
    ev.add_argument("--iou", type=float, default=0.5, help="overlap needed to count as found (default 0.5)")
    ev.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"], help="default auto")
    ev.set_defaults(func=cmd_evaluate)

    vt = sub.add_parser("video-test", help="score a detection run on the test videos: false alarms and missed moments")
    vt.add_argument("run", help="a finished detection run folder (runs/...)")
    vt.add_argument("--tests", help="test video folder (default: data/video-tests/<the run's dataset id>)")
    vt.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    vt.add_argument("--no-progress", action="store_true", help="no progress bars; print a line every 5%% instead")
    vt.set_defaults(func=cmd_video_test)

    ex = sub.add_parser("export", help="export a trained model for deployment")
    ex.add_argument("run", help="the run folder (runs/<name>-<date>-<time>)")
    ex.add_argument("--format", "-f", default="onnx", help="export format (default onnx)")
    ex.add_argument("--out", "-o", help="output folder (default: <run>/export/<format>)")
    ex.add_argument("--accept-license", action="store_true",
                    help="confirm you accept the license terms of a model that isn't green")
    ex.set_defaults(func=cmd_export)

    sv = sub.add_parser("serve", help="start the app and the backend API its screens talk to")
    sv.add_argument("--host", default="127.0.0.1",
                    help="address to listen on (default 127.0.0.1: this machine only; the API has no login)")
    sv.add_argument("--port", type=int, default=8765, help="port (default 8765)")
    sv.add_argument("--home", default=".", help="project folder: runs/, data paths and the job database "
                                                "(default: the current folder)")
    sv.add_argument("--registry", help="registry folder (default: the repo's registry/)")
    sv.add_argument("--open", action="store_true", help="open the app in the browser once the server is up")
    sv.add_argument("--exit-with-parent", type=int, metavar="PID",
                    help="shut down cleanly when process PID ends (used by the desktop app)")
    sv.set_defaults(func=cmd_serve)

    co = sub.add_parser("colab", help="write a Colab notebook that trains a run config (you run it in Colab)")
    co.add_argument("config", help="run config YAML")
    co.add_argument("-o", "--out", help="notebook file (default: <run name>.ipynb)")
    co.add_argument("--registry", help="registry folder (default: the repo's registry/)")
    co.set_defaults(func=cmd_colab)

    ir = sub.add_parser("import-run", help="add a run folder zipped elsewhere (e.g. the Colab notebook's) to runs/")
    ir.add_argument("archive", help="the .zip file")
    ir.add_argument("--runs", default="runs", help="folder to put it in (default: runs)")
    ir.add_argument("--name", help="run name (default: the run's own)")
    ir.add_argument("--registry", help="registry folder (default: the repo's registry/)")
    ir.set_defaults(func=cmd_import_run)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
