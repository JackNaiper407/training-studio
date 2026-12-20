# Training Studio: project context for Claude Code

This file is the full context from the planning session where this project was designed. Read it fully before doing any work. Then follow the **Build plan** one step at a time, and stop for review after each step.

---

## 1. What we're building

A **desktop-first app (later also a web app) for training and evaluating machine-learning models of any type**, with a UI. The first real use case is **detecting smoking in videos** (CCTV-style footage).

Core goals, in the owner's words:
- "Train any model on any topic and evaluate it."
- "Licensed / non-licensed or any other type": no model is blocked because of its license.
- "Dynamic and flexible so we have all the options": models, tasks, frameworks and compute backends are plug-ins, never hard-coded.
- Open-source tooling, so there are no license fees. The owner wants to be able to use trained models in **private / commercial products**.

---

## 2. Decisions made (and why)

| # | Decision | Reason |
|---|---|---|
| D1 | **Plug-in architecture driven by a registry** (tasks, framework plug-ins, models, compute adapters). The UI is generated from registry data. | "Any model" can't be hard-coded. New things are added as registry entries plus small Python classes. |
| D2 | **Three levels of model support:** (1) built-in tasks via Hugging Face `transformers`; (2) framework plug-ins (Ultralytics, MMDetection, timm, PyTorchVideo, TRL/PEFT, XGBoost/LightGBM); (3) **bring your own code** (script or Docker image). | Level 3 makes it truly "any model". Levels 1–2 get rich evaluation screens. |
| D3 | **License tracking, not license blocking.** Every model and dataset has a license class. Trained models **inherit the worst class** of their model and dataset. Export of a non-green model needs an "I understand" confirmation. | Training anything is fine for research. Risk only appears when shipping, so warn there. |
| D4 | **Compute is pluggable:** own GPU machine (worker agent), cloud + Kubernetes via **SkyPilot**, **Kaggle** (API-pushed notebooks), **Colab as manual only** (generate a notebook the user runs by hand). | Flexibility, from free to large GPUs. Colab's free tier disallows remote control, so it isn't automated. |
| D5 | **Same job spec everywhere:** a container image + config + dataset location. Shared storage for data and artifacts, and one MLflow server for all runs. | A run behaves the same on any backend, and Compare works across backends. |
| D6 | **Build the UI as a web app and wrap it with Tauri for desktop.** Backend in Python (FastAPI). The UI talks to the backend **only through the API**. | One codebase gives desktop now and web later with no rewrite. Native toolkits (PyQt is GPL) would force a rewrite and bring license issues. |
| D7 | **Config-driven:** every run is a YAML config. The UI produces configs, and the CLI can run them: `studio train config.yaml`. | Reproducible, scriptable, and the UI is optional. |
| D8 | **Default commercial-safe detector for the smoking use case: RT-DETRv2 (Apache-2.0)** via `transformers`, with **D-FINE** (Apache-2.0) as the alternative. Ultralytics YOLO is supported but flagged **AGPL-3.0** (yellow). | Ultralytics states that trained models are AGPL by default, and that its enterprise license is needed even for internal business tools. |
| D9 | **Build narrow first:** v1 = local GPU + Kaggle, object detection + image classification. Other tasks and backends come later as plug-ins. | A platform designed for everything at once usually never ships. |

---

## 3. Architecture

```
 ┌──────────────────────────────────────────┐
 │ UI: React + TypeScript (Vite)            │  desktop: wrapped with Tauri
 │ screens generated from registry data     │  web: same build served by backend
 └───────────────────┬──────────────────────┘
                     │ HTTP/JSON + WebSocket/SSE (live progress)
 ┌───────────────────▼──────────────────────┐
 │ Backend API: FastAPI (Python)            │
 │  - projects, datasets, registry, runs    │
 │  - license resolution, estimates         │
 │  - job queue (Redis + worker, or a       │
 │    simple SQLite-backed queue for v1)    │
 └───────┬──────────────────────┬───────────┘
         │ job spec             │ metrics / artifacts
 ┌───────▼────────────┐  ┌──────▼─────────────────────┐
 │ Compute adapters   │  │ MLflow tracking server      │
 │  local worker      │  │ storage: local disk → MinIO │
 │  kaggle (API push) │  └─────────────────────────────┘
 │  skypilot (cloud)  │
 │  k8s, colab(manual)│
 └───────┬────────────┘
         │ runs
 ┌───────▼─────────────────────────────────┐
 │ Training runner (same code everywhere)  │
 │  loads config → framework plug-in →     │
 │  train → evaluate → log to MLflow       │
 └─────────────────────────────────────────┘
```

**Rules:**
- The UI never does work itself. It only calls the API.
- The training runner must run standalone from a config, with no backend needed. That's how it runs on Kaggle, Colab and in the cloud.
- Each plug-in = a registry entry (data) + a Python class (behaviour).

### Portability: runs on any machine (owner requirement)

The app and the repo must work on **any machine**, not just the one it was developed on. The owner develops on **Windows and macOS (Apple Silicon)**, and may use Linux GPU servers.
- **Device selection is automatic:** `cuda` → `mps` (Apple GPU) → `cpu`, overridable in the run config (`device: auto|cuda|mps|cpu`). Never hard-code `"cuda"`.
- **Hardware is detected at runtime** (GPU name, VRAM, or none). The `local` compute instance reports the real machine, never assumed values like the prototype's RTX 4090.
- **No GPU is a supported case:** small jobs run on CPU, and big jobs go to Kaggle or cloud. The UI says so instead of failing.
- **Platform-specific features degrade gracefully.** For example, fp16 falls back where MPS or CPU doesn't support it, and TensorRT export is hidden on macOS. Docker GPU passthrough isn't available on macOS.
- **Code rules:** use `pathlib` for paths; no shell-specific scripts (Python entry points or cross-platform task runners only); no absolute paths in configs or the repo. Line endings are LF (`.gitattributes`).
- **Installs are reproducible per OS:** `pyproject.toml` plus a lockfile. PyTorch is installed per platform (CUDA build on NVIDIA machines, default build on macOS, CPU build elsewhere), documented in the README.
- **Tests must pass on CPU,** so the suite runs on every machine, including macOS and CI. GPU tests are marked and skipped when there's no GPU.
- **Machines that reset on restart** (the owner's Windows PC has Reboot Restore: C: goes back to a snapshot at every restart, D: is kept): tools live on the kept drive (`D:\DevTools`: uv, uv's Python, portable Node.js and GitHub CLI, caches), so the project's `.venv` survives. A per-window script puts them on PATH; GitHub sign-in is redone after each restart. Never install anything there that must survive a restart unless it goes on D:. Setup and after-restart routine: README, *PCs that reset on restart*.

---

## 4. Plug-in registry spec

The JSON files in `registry/` are exported from the prototype and are the starting data. Schemas (implemented as Pydantic models in `studio/core/registry.py` in Step 1; JSON keeps the short keys, and Python uses readable aliases such as `setting.key` for `k` and `model.license_class` for `lic`):

### Task (`registry/tasks.json`)
```json
{"id":"detection","name":"Object detection","formats":["COCO JSON","YOLO txt","Pascal VOC"],
 "metrics":["mAP50","mAP50-95","Precision","Recall"],"kind":"vision"}
```
`kind` ∈ `vision | video | text | llm | tabular | audio | custom` (`audio` was added in Step 1; no audio task is registered yet). It drives which evaluation views and "Try it" inputs are shown.

### Framework plug-in (`registry/plugins.json`)
```json
{"id":"hf","name":"Hugging Face Transformers","license":"Apache-2.0",
 "tasks":["detection","classification"],
 "settings":[{"k":"epochs","l":"Epochs","t":"number","d":40,"min":1,"max":500,
              "p":{"fast":15,"balanced":40,"accurate":80}},
             {"k":"imgsz","l":"Image size","t":"select","o":[512,640,800,960],"d":640,"tasks":["detection"]},
             {"k":"fp16","l":"Mixed precision","t":"bool","d":true,"adv":1}]}
```
A plug-in entry may also have `impl`: the Python class that does the work, as `"package.module:ClassName"` (e.g. `"studio.plugins.frameworks.hf:HuggingFace"`). Entries without `impl` still show in the UI and their configs validate, but `studio train` says the plug-in can't train yet (added in Step 2).
Setting fields: `k` key, `l` label, `t` type (`number|select|bool|text`), `d` default, `o` options, `min`/`max`/`step`, `p` preset values (`fast|balanced|accurate`), `tasks` (limit to these tasks), `adv` (advanced section). **The UI builds the settings form from this.** Python side: `class FrameworkPlugin` with `validate(config)`, `train(config, data, out, logger)`, `evaluate(...)`, `predict(...)`, `export(format)`.

### Model (`registry/models.json`)
```json
{"id":"rtdetr18","name":"RT-DETRv2 r18","ref":"PekingU/rtdetr_v2_r18vd","task":"detection","plugin":"hf",
 "source":"Recommended","lic":"green","license":"Apache-2.0","params":20,"vram":9,"speed":4,"acc":0.80,"pre":"COCO"}
```
`lic` ∈ `green` (permissive) · `grey` (unknown) · `yellow` (copyleft / custom terms, e.g. AGPL, Llama, Gemma) · `red` (non-commercial). `params` in millions, `vram` = GB at default settings, `speed` 1–5, `acc` 0–1 are **indicative sample values in the prototype**. In the real app, read the license, size and task from Hugging Face model card metadata where possible, and keep curated values for "Recommended".

### Compute adapter (`registry/adapters.json`) and compute instances (`registry/compute.json`)
Adapter = a backend type with its config fields (rendered as the "Add backend" form). Instance = a configured backend (`vram`, relative `speed`, `cost` per hour, `manual` flag). `registry/gpus.json` maps GPU name → `[vram_gb, relative_speed, usd_per_hour]` (sample values). **Credentials are never entered in the UI.** They're configured on the machine running the backend (env vars or config files).

### Datasets and projects
See `registry/datasets.json` and `registry/projects.json`. A dataset has a task, format, size, class counts, split `[train, val, test]`, a license and `lic`, and optionally `path` (where the files are on this machine) and `alert_classes` (which classes raise an alert in video; default all).

### License rules
- Severity order: `green(0) < grey(1) < yellow(2) < red(3)`.
- Run / trained model class = `max(model.lic, dataset.lic)`.
- Training is never blocked. Export of any class above green needs explicit confirmation. Export bundles carry the license notices.
- Model picker filters: any · commercial-safe only · no copyleft/non-commercial.

---

## 5. UI screens (see `prototype/index.html`)

The prototype is a working, clickable single-file mock with simulated training. **Use it as the UX reference**, not as production code. Open it in a browser.

Sidebar: **Data · Train · Runs · Evaluate · Compare · Try it · Export · Compute · Plug-in registry**, with a project switcher in the top bar.

- **Data:** dataset stats, class balance bars, split, license badge, automatic warnings (imbalance >3×, <500 examples, non-commercial license), import form.
- **Train:** task → dataset (filtered by task) → model picker → compute → presets + generated settings form (basic/advanced) → estimates (time, GPU memory vs available, cost, resulting license) → inline warnings → "View config" (YAML) → Start. A bake-off trains extra ticked models on 20% of the data.
- **Model picker:** tabs Recommended / Hugging Face Hub / Framework catalogs / My models / All / Import. Search, license filter, "fits on selected compute" filter, sort. A "Help me choose" wizard (where it runs, speed vs accuracy, commercial use) recommends the top 3.
- **Runs:** status, progress, live loss sparkline, compute, license, Stop / Resume / Evaluate / Duplicate.
- **Evaluate:** metric cards (from task metrics), per-class bars, confusion matrix, gallery of mistakes. Evaluation always uses the held-out test split.
- **Compare:** tick runs → metric bars side by side, with differing settings highlighted.
- **Try it:** upload an image or video (or text for text/LLM tasks) and run the model. For video, a timeline of detected segments.
- **Export:** format by task kind (ONNX, TensorRT, OpenVINO, TorchScript, HF folder; LLM: merged weights, LoRA adapter, GGUF), a license check with confirmation, and the CLI command shown.
- **Compute:** backend cards (GPU memory, speed, cost, status) and an "Add backend" form generated from the adapter fields.
- **Plug-in registry:** counts, add entries as JSON with validation, explanation of how each entry is used.

UI stack decided: **React + TypeScript, Tailwind + shadcn/ui, ECharts (charts), TanStack Query, Tauri** (all MIT/Apache).

---

## 6. Tech stack (all permissive licenses unless noted)

| Area | Choice |
|---|---|
| Training core | PyTorch, Hugging Face `transformers` + `datasets` + `accelerate` (Apache-2.0) |
| Detection metrics | `torchmetrics` MeanAveragePrecision (needs `torchvision` + `pycocotools`) |
| Augmentation | `torchvision.transforms.v2` (BSD). **Not** `albumentations`: its maintained successor (AlbumentationsX) is AGPL-3.0 / commercial (decided in Step 2) |
| Video I/O | OpenCV (Apache-2.0) |
| LLM fine-tuning | TRL + PEFT (Apache-2.0) |
| Tracking | MLflow (Apache-2.0), optional extra `tracking`; local storage is SQLite (`mlflow.db`) because MLflow 3 retired the plain `./mlruns` folder store. Every run also writes `metrics.jsonl` |
| Hyperparameter search (later) | Optuna (MIT) |
| Data versioning (later) | DVC (Apache-2.0) |
| Configs | YAML + Pydantic (Hydra optional) |
| Backend | FastAPI (MIT) |
| Cloud compute | SkyPilot (Apache-2.0) |
| Labeling (external) | CVAT, Label Studio |
| Deployment format | ONNX + ONNX Runtime (MIT) |
| Desktop shell | Tauri (MIT/Apache-2.0) |
| Optional plug-ins with restrictive licenses | Ultralytics (**AGPL-3.0**): mark it yellow and keep it in an optional dependency group |

---

## 7. Verified facts and gotchas (from the session)

- **Working reference:** `notebooks/smoking_detector_training.ipynb` fine-tunes RT-DETRv2 on a COCO-format dataset with the HF `Trainer`, evaluates mAP with torchmetrics, and runs video inference with temporal smoothing (a smoking event needs ≥5 hits in the last 10 checked frames). The whole pipeline was tested end-to-end on synthetic data in a CPU sandbox; it hasn't been trained on real data yet. **Port this logic into the `hf` detection plug-in.**
- Checkpoints: `PekingU/rtdetr_v2_r18vd` (also r50vd), `ustc-community/dfine-small-coco` / `dfine-medium-coco`. Load with `AutoModelForObjectDetection.from_pretrained(ckpt, id2label=..., label2id=..., ignore_mismatched_sizes=True)` and `AutoImageProcessor`.
- **Gotcha:** with a recent `transformers` (5.x), `load_best_model_at_end=True` produced missing/unexpected-key warnings when the Trainer reloaded the best checkpoint. Fix used: set `metric_for_best_model="eval_loss"` **without** `load_best_model_at_end`, then `from_pretrained(trainer.state.best_model_checkpoint)` and save that.
- Use `prediction_loss_only=True` and `remove_unused_columns=False` for detection training. The collate function stacks `pixel_values` and keeps `labels` as a list.
- Roboflow COCO exports add an empty "parent" category. Build the label map only from categories that actually have annotations.
- `torchmetrics.detection.MeanAveragePrecision` fails to import without `torchvision`.
- The DETR-family loss (Hungarian matching) needs `scipy`; transformers doesn't install it for you.
- RT-DETR emits 300 boxes per image; COCO mAP counts the top 100, so the scorer keeps the 100 most confident.
- Loading a COCO-pretrained detector for our classes prints "MISMATCH … Reinit due to size mismatch" for the class heads. That's expected (`ignore_mismatched_sizes=True`).
- Tests build a tiny random RT-DETRv2 offline (`tests/conftest.py`); it needs `decoder_layers >= 2` and `decoder_in_channels` equal to the encoder hidden size.
- **Resume:** `studio train --resume RUN_FOLDER` continues from the newest *complete* checkpoint (checked without loading: safetensors length vs header, torch zip files openable). Incomplete ones become `broken-checkpoint-N`, which the Trainer's `checkpoint-*` rotation ignores. Metric rows past the checkpoint are trimmed, the MLflow run id in run.json is reused, and a `.lock` file (msvcrt/fcntl lock, freed by the OS on crash or power cut) stops two processes training into one folder. The Kaggle adapter (Step 6) and the Runs screen's Resume button build on this.
- **Predict/export (Step 3):** alert classes come from the dataset's `alert_classes` in the registry (copied into run.json and the ONNX bundle). Smoothing = ≥ `min_hits` of the last `window` checked frames; segment times are the first/last hit, not the trigger time. Video checks ~`--rate` frames/s, written with OpenCV `mp4v` (plays in VLC; browsers may need H.264, which OpenCV's Windows wheel can't write).
- **ONNX export:** PyTorch's TorchScript exporter (`dynamo=False`, opset 17, dynamic batch) works for RT-DETRv2; the dynamo exporter is only a fallback. The export compares ONNX Runtime with PyTorch on a batch of 2. A barely trained model can have exactly tied encoder scores, so the runtimes keep different (equal) candidates; the check then compares the top scores regardless of order. The bundle's numpy/Pillow preprocessing differs from transformers' torchvision resize by rounding (≤ 2/255 per pixel), which moves scores by up to ~0.03.
- The runner (`studio train`) always trains on the machine it runs on. The config's `compute` is recorded only; sending work to another machine is the backend's job (Step 4).
- **Backend (Step 4):** jobs (train, resume, export) live in `.studio/jobs.db`; the run folder stays the record of the run. The worker runs each job through the compute instance's adapter (registry `adapters[].impl`, like plug-ins); "This machine" (`local`) runs `studio ...` as a separate process, one at a time, and reports detected hardware instead of registry values. Live progress is file-based so it works for any process: the runner writes `progress.json` (throttled to 1/s, atomic replace) and stops cleanly when a `.stop` file appears (saves a checkpoint at that step, status `stopped`, `studio train` exit code 3). Stop requests older than the session's start are ignored, so a stale one can't stop a resume, but one made while a job is starting up is kept. Run ids are folder names; command-line runs under `runs/` are listed too, and a run whose run.json says `running` but whose lock is free is shown as stopped (power cut). The API binds to 127.0.0.1, checks the Host header (DNS rebinding) and refuses state-changing requests from other sites' pages (Origin header); allowed browser origins are localhost (dev UI) and Tauri.
- **UI (Step 5):** `studio serve` also serves the built app from `ui/dist` (a catch-all route registered last; `/api/...` never falls back to the app, and unknown paths get index.html so the app's own links work on reload). `ui/dist` is built per machine (`npm install && npm run build` in `ui/`) and not committed; without it, `/` explains how to build. Development: `npm run dev` (Vite on :5173) forwards `/api` to the backend. Components are written by hand with Tailwind in the shadcn/ui style (no component library), colours come from the prototype, and there are no CDNs or web fonts (offline desktop). The settings form is built from the plug-in's `settings` (`ui/src/lib/settings.ts`): only values that differ from the chosen preset go into the config. Live progress uses EventSource; the server resends everything on each (re)connection, so the client starts from empty lists on every `open`. UI tests: Vitest + Testing Library (`npm test`), no browser or backend needed.
- **Step 5b backend:** new job kinds `predict` (Try it upload) and `analyze` (`studio evaluate` → `analysis.json`: confusion matrix with "background"/"missed" and per-image outcomes; same-class matches first, then a leftover pair of different classes counts as "wrong class"). A finished detection training queues its analysis automatically. Short jobs (export, predict, analyze) run next to a training, one at a time per compute; trainings stay one at a time. File routes (`studio/backend/media.py`) serve only from inside a dataset split or a job's output folder. Uploads go to `<run>/predictions/<name>-<time>/input/`, with names cut to 24 characters: Windows refuses paths over 260 characters and Roboflow file names are 60+. run.json now records the dataset path with `/` (readers accept either), so Windows runs work on macOS. Compute registry entries have `config` (the adapter's fields; never credentials). Chart colours: validated categorical slots 1–4 (Compare caps at 4 runs), one sequential hue; every chart also writes its numbers as text.
- **Image classification (Step 6a):** dataset readers are picked by format (`studio/data/__init__.py`: COCO JSON or folder per class). Preprocessing is a squash resize to `imgsz` × `imgsz`, then the checkpoint's mean/std (timm `data_config`, else ImageNet), recorded in `model/studio-preprocess.json` with the labels so predict and the ONNX bundle repeat it exactly. ViT at a size other than its own gets `interpolate_pos_encoding=True`. **timm gotcha:** the transformers timm wrapper saves the *checkpoint's* `label_names` in config.json; we rewrite them and read labels from studio-preprocess.json. Hub id for EfficientNet-B0 is `timm/efficientnet_b0.ra_in1k` (`timm/efficientnet_b0` doesn't exist). Which inputs "Try it" offers comes from the task (`TRY_MEDIA` in `studio/backend/runs.py`, sent as `run.try_media`); classification takes images only. Scores: Accuracy, F1 (macro), Precision, Recall (macro over classes in the test split); `analysis.json` lists every test image, wrong answers first.
- **Remote training (Step 6b):** Kaggle and Colab run one script, `studio/plugins/compute/remote_session.py`, sent with its parameters base64-encoded inside it. It carries the `studio` package, registry and pyproject.toml as a zip (`remote.code_bundle`), pip-installs the dependencies except torch/torchvision (keeps the platform's CUDA build), finds the dataset folder (a folder with `train/`, wherever the platform mounted it, or inside a zip/tar), runs `studio train` (or `--resume` when the run folder exists) and prints marker lines `STUDIO-PROGRESS|METRIC|NOTE|STATUS:<base64>` that home reads from the log. Near the session limit it writes `.stop` itself, so the checkpoint is complete. A finished run drops its checkpoints before upload/download. Home rewrites the run's dataset path to this machine's copy (`localize_run`); the run keeps the home config as `home-config.yaml` for `import-run`.
- **Kaggle facts (CLI 2.2.5, checked 2026-12):** sign-in is `kaggle auth login` (browser OAuth), or `KAGGLE_API_TOKEN` / `~/.kaggle/access_token`; the app only runs `kaggle config view` to learn the username and never prints tokens. Notebook address = title lower-cased with dashes, so titles are the slug, at most 50 characters. `machine_shape`/`--accelerator`: `NvidiaTeslaT4` (T4 ×2), `NvidiaL4`; P100 is retired. There's no command to stop a running session (only `kernels delete`), so Stop = no new sessions, Force stop = delete. `kernels logs` reads a running session's log; `kernels output --file-pattern` filters downloads. An earlier notebook's output is an input of the next (`kernel_sources`), which is how sessions hand over checkpoints. The CLI pulls in text-unidecode (Artistic/GPL), so it's the optional extra `kaggle`. Limits as commonly reported: 12 h per GPU session, about 30 GPU hours a week (check your account).
- **Compute adapters for remote work** set `stops_with_backend = False`: closing the app leaves the remote session running; the worker marks the job stopped with a note, and Resume first collects (or waits for) the session it missed. Short jobs (export, predict, analyze) of a Kaggle run go to an internal LocalAdapter.
- **Fewer false alarms (Step 8, 2026-12-20):** Try it rows can be marked *Correct* / *False alarm* (`<prediction>/feedback.json`). A false alarm saves up to 12 of its hit frames (from `<name>-detections.jsonl`, read from the uploaded video with OpenCV) as **hard negatives**: `data/hard-negatives/<dataset id>/` is a COCO folder of images with no boxes plus `studio-dataset.json` (license grey by default: the user's own footage; `sources` maps `<prediction folder>@<alert start>` to its images so unmarking removes them). A run config's `extra_train: [{path, license, lic}]` adds other COCO folders' train images (classes matched by name; `studio/data/coco.py: merge_extra`), detection + This machine only; the run's license is the worst of model, dataset and extras. **Test videos** (`data/video-tests/<dataset id>/tests.json` + `videos/`, hard-linked where possible) are made once every alert is checked: reference ranges = alerts marked correct + "missed" moments; everything else should be quiet. **`studio video-test RUN`** (job kind `videotest`, a light job) checks frames at score 0.3 without an annotated video, caches them in `<run>/video-test/<id>/` (reused while the video's size/mtime are unchanged), and writes `<run>/video_test.json`: false alarms (alerts overlapping no reference range) per hour, real moments caught, per video, plus a sweep of min score × hits re-scored from the saved frames, and a recommendation (fewest false alarms that still catches every moment the current settings catch; none when the test videos have no real moments). "Use for this model" stores `alert_settings` in run.json; `studio predict` / Try it use them when no `--conf`/`--min-hits`/`--window` is given (the upload form sends `conf` only if the slider was moved).
- **Choosing classes (2026-12-20, owner: "only smoking and cigarette, not not_smoking"):** run config `classes: [cigarette, smoking]` (detection) drops the other classes' boxes from train and valid (`keep_classes` in `studio/data/coco.py`); their images stay, empty, as negatives. Test scoring and `studio evaluate` already map categories to the model's classes by name, so the dropped class is simply ignored there. The run's `alert_classes` are narrowed to the chosen classes; run.json records `classes` and `extra_train` (Compare shows both; Duplicate keeps them). Train screen: "Classes to train" checkboxes. Try it hides non-alert classes' boxes unless "Also show …" is ticked.
- **Improving a trained model (2026-12-20):** config `start_from: <finished run folder>` (detection, This machine) loads that run's `model/` instead of the model's download; `prepare` checks it's a finished run of the same task and model (same registry id, or same ref for inline models) and carries its license class over. The run page's **Train more from this model** opens Train with `?from=<run>&continue=1`: same data/classes/extras, `startFrom` = the run's `path`, and a shorter, gentler training (epochs 15, lr 2e-5, warmup 100, only for settings the plug-in has). Train screen **Also train on**: other COCO datasets of the task as `extra_train` entries, with a warning when no class name matches (their images would count as empty). Advice given to the owner: train on old + new together, not new alone (forgetting). Fix: `studio train` run folders started in the same second no longer collide (`-2`, `-3`).
- **Merging datasets (2026-12-20):** `studio/data/builder.py`. A recipe (`id`, `name`, `classes`, `sources: [{dataset | path, mapping}]`, `split: keep`) maps each source class to a new class, `remove` (drop boxes, keep image as a negative) or `skip` (leave images with it out); unmapped classes get a suggestion (`suggest`: same name/plural, synonyms, contains; not_/no_/person → remove; unknown → skip, the safe choice). Splits stay as the sources have them (owner chose this: test images never trained on); a one-split source (hard negatives) goes to train. Output `data/<id>/` is plain COCO (hard links, else copies; names `s<n>-<stem>` ≤ 40 chars) + `recipe.json` (with the mapping written out) + `ATTRIBUTION.txt`; license = worst of sources. Registered in `registry/datasets.json`; a rebuild replaces its entry and only ever deletes inside a folder that has recipe.json. API: `POST /api/datasets/merge/preview`, `POST /api/datasets/merge`, `GET /api/datasets/{id}/recipe`, `GET /api/datasets/{id}/download` (zip of any dataset). CLI: `studio data build RECIPE.json [--dry-run] [--home]`. Data screen: Merge datasets, Rebuild or change, Download .zip.
- **MLflow metric names** may only hold letters, digits, `_ - . / space`; names are cleaned before logging (`mlflow_name`), and an MLflow error is only a warning, since metrics.jsonl keeps every number.
- **Kaggle:** about 30 GPU hours per week per user, plus per-session time limits, so long jobs need checkpoint + auto-resume. **Colab free tier:** remote control (SSH, remote desktop) is disallowed and such runtimes may be terminated, so Colab stays a manual "copy this notebook" path. **Hugging Face AutoTrain** is no longer maintained, so don't build on it.
- **Dataset licenses matter as much as model licenses:** CC BY 4.0 and CC0 are OK commercially (with attribution); CC BY-NC is not.
- Some Hub models are non-commercial (for example, entries in the registry such as VideoMAE, ConvNeXt V2 and SegFormer are marked red). **Verify every license on the model card before marking it green.** The prototype values are a starting point, not legal advice.

---

## 8. Proposed folder structure

All Python code lives in one package, `studio/`, so that generic names like `backend` and `plugins` never clash with other libraries on import (decided in Step 1).

```
training-studio/
  CLAUDE.md                 ← this file
  pyproject.toml, uv.lock   ← one lockfile for Windows, macOS and Linux
  registry/                 ← JSON registry (seed data from the prototype)
  prototype/index.html      ← clickable UX reference (single file)
  notebooks/                ← working RT-DETRv2 notebook (reference implementation)
  studio/                   ← the Python package
    cli.py                  ← `studio` command (check, registry/config/data check, data build, train [--resume], predict, evaluate,
                              video-test, export, serve, colab, import-run)
    core/                   ← registry models + loader, license rules, run-config schema (no heavy ML imports)
    data/                   ← dataset readers (COCO JSON, folder per class), framework-agnostic; hard_negatives.py,
                              video_tests.py (Step 8), builder.py (merge datasets)
    eval/                   ← scoring shared by plug-ins (detection: mAP, precision, recall); analysis.py (mistakes);
                              video.py (false alarms per hour, alert-settings sweep)
    inference/              ← predict (images, video segments) and the ONNX bundle runner; no training code
    runner/                 ← standalone training runner (`train.py`), device + hardware detection, tracking,
                              progress.json and stop requests (`progress.py`), resume (`resume.py`), video_test.py
    plugins/
      frameworks/           ← hf/, ultralytics/, timm/, trl/, xgb/, byo/
      compute/              ← base.py (ComputeAdapter), local.py, kaggle.py, colab.py (notebook), remote.py +
                              remote_session.py (shared by remote backends); later skypilot, k8s
    backend/                ← FastAPI app (app.py), job queue (jobs.py, SQLite), worker.py, runs.py (run views),
                              estimates.py, media.py (images, uploads, analysis, export downloads), feedback.py (alert
                              checks, hard negatives, test videos), dataset_builder.py (merge API)
  desktop/                  ← Tauri 2 shell (src-tauri/: Rust, tauri.conf.json, icons; splash/: start-up page); starts the backend
  ui/                       ← React + TS app (Vite; later wrapped by Tauri): src/lib (API client, Train logic, live
                              progress), src/components, src/pages; `npm run build` → ui/dist, served by `studio serve`
  configs/examples/         ← sample run configs
  docs/                     ← design notes, ADRs, design-chat-history.txt
  tests/                    ← run on CPU on any machine
```

**Run config (Step 1):** see `studio/core/config.py` and `configs/examples/`. A config names registry entries by id, or describes a model (`ref`, `plugin`, `license`, `lic`) or dataset (`path`, `format`, `license`, `lic`) inline. `settings` holds only overrides; everything else comes from the plug-in's preset defaults. `subset` (a count or a fraction < 1) trains on a seeded random sample of the training images only; validation and test stay whole, and the label map comes from the full training split. Unknown keys are rejected, which catches typos. Registry datasets may carry a `path`; the config's `data_path` overrides it.

---

## 9. Build plan (do one step at a time; stop for review after each)

**Step 0: Environment check.** Confirm Python 3.11/3.12, Node 20+, Git, `nvidia-smi`, and that CUDA works with PyTorch. Create a venv, `pyproject.toml` (uv or pip), `.gitignore`. Don't install restrictive-license packages by default.
The setup must work the same on Windows, macOS and Linux, with or without a GPU (see *Portability*). The venv is per machine and never committed.
*Done when:* a small check script prints the detected device (`cuda`, `mps` or `cpu`) and PyTorch runs a tensor operation on it. Setup steps are in the README for Windows and macOS.

**Step 1: Registry + config models.** Pydantic models for every registry type, a loader for `registry/*.json`, validation (unknown task or plug-in references, bad license class), license resolution (`worst()`), and a YAML run-config schema.
*Done when:* unit tests load the shipped registry and reject broken entries.

**Step 2: Standalone runner + HF detection plug-in.** `studio train config.yaml` runs end-to-end, porting the notebook: COCO loader, augmentations, Trainer, best-checkpoint reload, mAP evaluation on the test split, MLflow logging, saving the model and an `eval.json`.
The runner picks the device automatically (`cuda` → `mps` → `cpu`). A tiny-dataset smoke test runs on CPU in the test suite.
*Done when:* it trains on a small real smoking dataset and reports mAP50, on a local GPU if the machine has one, otherwise on Kaggle. The CPU smoke test passes on any machine.
*Status (2026-12-19): done.* First real training: RT-DETRv2 r18 on the comvis-24phc smoking dataset (CC BY 4.0), quick-test config (300 of 896 training images, 10 epochs, frozen backbone, imgsz 512) on a 2-core laptop CPU in 2 h. Test split (110 images): **mAP50 0.665**, mAP50-95 0.349, Precision 0.726, Recall 0.573 (cigarette P 0.75 / R 0.72, not_smoking 0.65 / 0.54, smoking 0.81 / 0.46). Validation loss fell every epoch (36.7 → 9.2), best at epoch 9. Full run done on the Mac on 2026-12-20 (all 896 images, `mps`): test mAP50 0.871, Recall 0.801 (see Step 8). `studio train --resume` added for runs that stop partway.

**Step 3: Video inference + export.** `studio predict` on images/videos (boxes, smoothing, time segments as JSON) and `studio export --format onnx`, with a license check.
*Done when:* an annotated video, a segments JSON and an ONNX model come out of a trained run.
*Status (2026-12-19): done.* `studio predict` (image, image folder, video) and `studio export --format onnx`. On a 30 s demo video built from unseen test images (smokers at 8–18 s and 26–30 s), both the PyTorch model and the ONNX bundle found exactly 00:08–00:18 and 00:26–00:30, with no false alerts; ONNX was faster on CPU (1.5 min vs 2.5 min). Not yet tried on real CCTV footage.

**Step 4: Backend API.** FastAPI endpoints for projects, datasets, registry (read + add), runs (create, list, stop, resume, logs), evaluate, compare, export, plus estimates (time, VRAM, cost). A job queue with a **local worker** compute adapter. Live progress over SSE or WebSocket.
The local adapter detects and reports the real hardware of the machine it runs on (GPU name and VRAM, Apple GPU, or CPU only).
*Done when:* a run started via the API trains on the local machine (GPU or CPU) and streams progress.
*Status (2026-12-19): done.* `studio serve` (FastAPI on 127.0.0.1:8765, docs at /docs). Verified live on the real smoking dataset (16 images, 2 epochs, CPU): created via `POST /api/runs`, followed over SSE (step, time left, loss, log), stopped from the API (checkpoint at step 3, status stopped), resumed from checkpoint-3 and finished with test scores. "This machine" reports the detected hardware; estimates learn from finished runs (the quick-test config is estimated at 2 h 03 min from the real 2 h run). Kaggle/cloud instances are listed but can't run jobs until their adapters exist (Step 6 / later).

**Step 5: UI.** React app reproducing the prototype screens against the real API: Train and Runs first, then Data, Evaluate, Compare, Try it, Export, Compute, Registry. Forms are generated from plug-in settings schemas.
*Done when:* the full smoking workflow works from the UI.
*Status (2026-12-19): done.* 5a: app frame (sidebar, project switcher, compute status, backend-down notice), **Train** (task, dataset, model with search and license filter, compute, presets, generated settings form with advanced section, subset, live estimate and problems, View config, Start) and **Runs** (list; run page with live progress, time left, loss chart, log, Stop / Resume / Duplicate, test scores per class). Verified in Edge on the real smoking data: a run started from the Train screen, followed live, stopped at step 3 (7 s), resumed from its checkpoint and finished with scores. 5b: **Data** (splits, class balance, warnings, image preview with boxes, add a dataset from a folder), **Evaluate** (scores, per-class recall/precision, confusion matrix, mistakes gallery from `studio evaluate`), **Compare** (up to 4 runs, differing settings highlighted), **Try it** (upload image/video; boxes or alert timeline), **Export** (ONNX, license confirmation, zip download), **Compute** (real hardware; "Add backend" form from adapter fields), **Plug-in registry** (browse, add as JSON). Verified in Edge on the real data: the quick-test run's analysis matches its eval.json exactly (e.g. cigarette recall 41/57 = 0.72); the 30 s demo video uploaded through Try it found 00:08–00:18 and 00:26–00:30 in under 3 min on CPU.

**Step 6: Second task + Kaggle adapter.** Image classification (HF + timm). A Kaggle compute adapter (push a kernel via the Kaggle API, poll it, collect artifacts, auto-resume across sessions). Colab "generate notebook" path.
*Status (2026-12-19): done (6a image classification, 6b Kaggle adapter and Colab notebook).* Datasets in "folder per class" format (`train/<class>/*.jpg`, `valid`/`val`, `test`; Roboflow's "Folder Structure" export), trained by `hf` (ViT and other `AutoModelForImageClassification` models) or `timm` (through transformers' timm wrapper). Predict (images only), evaluate, ONNX export and the Data / Evaluate / Try it screens all handle it. Real check: EfficientNet-B0 on person crops cut from the smoking dataset's smoking / not_smoking boxes (`data/smoking-crops`, not in the registry), 400 training images, 4 epochs, CPU, 7 min. Test split (114 images): **Accuracy 0.956**, F1 (macro) 0.956 (smoking P 0.93 / R 0.98, not_smoking 0.98 / 0.93).
6b: **Kaggle** (`studio/plugins/compute/kaggle.py`): private dataset upload once per content, one private notebook per session, live progress from the session log, automatic next session after the time limit, results brought home; tested against a pretend Kaggle that really runs each pushed notebook (two sessions, resume between them, stop, failure, app closed mid-session). **Not yet run on real Kaggle:** that needs the owner's Kaggle sign-in (`uv sync --extra kaggle`, `uv run kaggle auth login`) and phone verification. **Colab**: `studio colab CONFIG` / the Train screen's "Download Colab notebook"; run folder on Google Drive (Run all again resumes); `studio import-run ZIP` / Runs > Import a run brings it back. Its training cell was run here as Colab would; not yet run in real Colab.

**Step 7: Tauri desktop wrap.** Package the UI; the backend runs locally (separate Python process or Docker for v1).
*Status (2026-12-19): in progress, code written, not yet built.* `desktop/` holds a Tauri 2 shell (`src-tauri/src/main.rs`, start-up page `splash/`, icons from `icon-source.png`). On launch it finds the project (`STUDIO_PROJECT_DIR`, then `desktop.json` in the app's settings folder, then the folders around the exe; remembers it in `desktop.json`), reuses a backend already serving this project on 8765, else runs `uv run --project <root> studio serve --port <8765 or free> --home <root> --exit-with-parent <app pid>` with a random secret in `STUDIO_SHUTDOWN_TOKEN` (log: `.studio/desktop-backend.log`), waits for `/api/health`, then navigates the window to the backend's URL (same origin, so the UI is unchanged). On exit it calls `POST /api/shutdown` (header `X-Studio-Shutdown`; 404 unless a token was given, 403 on a wrong token or a foreign Origin) and waits up to 2 min, so local trainings checkpoint; Kaggle runs keep going. `studio serve --exit-with-parent PID` (`studio/backend/parent.py`) shuts down cleanly if the app dies. Tested: `tests/test_desktop_backend.py` (token rules, parent watch, a real `studio serve` stopped by request and by its parent ending).
*Update (2026-12-20):* **first real build done on the Mac** (macOS, Apple Silicon); it needed one Rust fix (a borrow error in `backend_exit_code`). The build produced `desktop/src-tauri/Cargo.lock`, which isn't committed yet (an app should commit it, for repeatable builds). How far the checks below got on the Mac wasn't recorded in the handover.
**Windows: not built yet:** the Windows dev PC has Reboot Restore (C: resets on restart) and a stuck Windows Installer blocked the Visual Studio Build Tools, so the plan is to build the Windows app with GitHub Actions and/or build and test on the Mac (`xcode-select --install`, rustup, then `npm install && npm run build` in `desktop/`). Still to check on the first real build: the Rust compiles, downloads (Export .zip, Colab notebook) and links opening a new window work in the webview, closing during a training checkpoints it, and the NSIS/dmg bundles.

**Step 8: Fewer false alarms (added 2026-12-20, from real video).** The full Mac run (RT-DETRv2 r18, all 896 images, 640 px, early stop after epoch 27, best 17; test mAP50 0.871, Recall 0.801; 1 h 14 min on an M5) still raised many false alarms on film footage (21 alerts in a 13.6 min clip, median box score 0.62). Built: alert checks on Try it, hard negatives + `extra_train`, test videos and the video test with settings sweep (see §7). Next: mark the clip's alerts, retrain with hard negatives, compare both runs on the video test.
Also added on the Mac the same day: training only chosen classes (`classes`), improving a trained model (`start_from`, Train more from this model, Also train on) and merging datasets (`studio data build`); see §7.
*Status (2026-12-20): built, retraining not done yet.* Written on the Mac, whose copy wasn't a git clone then: the 9 commits came to the Windows PC as `git format-patch` files in an email and were applied with `git am -3` onto main (no conflicts; author reset to the GitHub identity). Tests on Windows (CPU): Python 227 passed, 3 skipped; UI 35/35; UI build OK. Pushed to GitHub main (`07ed9aa`). Not done yet: retraining with hard negatives and comparing on the video test, and real CCTV footage.

**Later:** bring-your-own-code runner (Docker), SkyPilot cloud adapter + budgets, Ultralytics plug-in (optional, AGPL-flagged), video action recognition, text classification, LLM fine-tuning (TRL/PEFT, LoRA/QLoRA), tabular, Optuna search, bake-off, model-card license auto-detection, multi-user web deployment.

---

## 10. Working conventions for Claude Code

- One build step at a time. Show the plan for the step, implement it, run the tests, summarize, then **stop and wait for review**.
- Write tests with each step. Train the smoking detector end-to-end as early as possible (Step 2).
- Commit after each working step with a clear message. Never commit datasets, model weights, `.env` or credentials.
- Keep the default install commercial-safe. Put AGPL/GPL/non-commercial dependencies in optional extras and mark them in the registry.
- Never hard-code lists of models, tasks or backends in UI or API code. Add to the registry instead.
- Never put credentials in the UI, configs or the repo. Read them from env vars or local config on the machine.
- When unsure about a model's or dataset's license, mark it `grey` and say so.
- Every machine works from a git clone of the GitHub repo. If one can't reach GitHub, move its work as `git format-patch` files and apply them with `git am -3` on a branch, run the tests, then merge. Don't re-create changes by hand.

---

## 11. Open questions for the owner

Answered by the owner (2026-12-19):
- **Development and training machines:** flexible. Any machine and any compute backend. Development happens on Windows and macOS.
- **Users:** just the owner for now (single user, no logins). Keep the web/multi-user path open.
- **Where trained models run:** flexible (server GPU, CPU, edge). Keep export multi-format, with ONNX as the common base.
- **Problem types after smoking:** anything. Keep v1 narrow (D9), and add the rest as plug-ins.

- **First smoking dataset:** Smoking Detection by comvis-24phc on Roboflow Universe, CC BY 4.0 (green; attribution needed). Registry id `smoking`, folder `data/smoking`.

Still open: nothing right now.
