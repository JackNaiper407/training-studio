# Training Studio

A plug-in based app for training and evaluating any ML model, desktop first.

Start with CLAUDE.md: it has the full context, decisions and build plan.

- prototype/index.html: clickable UX prototype (open in a browser)
- notebooks/: working RT-DETRv2 smoking-detection notebook (reference)
- registry/: seed registry data (tasks, plug-ins, models, compute)
- studio/: the Python package: `core/` (registry, licenses, run configs), `data/` (dataset readers), `eval/` (scoring), `inference/` (predict, ONNX), `plugins/` (framework and compute plug-ins), `runner/` (training runner), `backend/` (the API), and the `studio` command
- configs/examples/: sample run configs
- docs/design-chat-history.txt: the planning conversation this project came from

## Setup

Works on Windows, macOS and Linux, with or without a GPU. The project uses
[uv](https://docs.astral.sh/uv/), which installs the right Python (3.12) and the
right PyTorch build for each machine from one lockfile (`uv.lock`).

### Setting up a new machine: checklist

Everything is installed once per machine. Only the first three are needed to train
and use the command line; the rest add the app and the desktop app.

| What | Needed for | Windows | macOS |
|---|---|---|---|
| Git + GitHub CLI (`gh`) | getting the code (private repo) | Git for Windows + https://cli.github.com | `xcode-select --install` (includes Git), `brew install gh` |
| uv | Python, PyTorch, the `studio` command | step 1 below | step 1 below |
| (the project itself) | everything | step 2 below | step 2 below |
| Node.js 20+ (LTS) | the app's screens | https://nodejs.org (installer or zip) | `brew install node` or https://nodejs.org |
| Rust | the desktop app | https://rustup.rs (`rustup-init.exe`) | `curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \| sh` |
| C++ build tools | the desktop app | Visual Studio **Build Tools**, workload "Desktop development with C++" (about 6 GB, needs admin) | `xcode-select --install` (already done above) |
| WebView2 | the desktop app | already part of Windows 10/11 | not needed (uses Safari's engine) |
| Kaggle CLI (optional) | training on Kaggle's free GPUs | `uv sync --extra kaggle`, then `uv run kaggle auth login` | same |

On a PC that resets at every restart (Reboot Restore and similar), install the tools on a drive that's kept instead: see
[PCs that reset on restart](#pcs-that-reset-on-restart).

Order: GitHub sign-in → uv → clone + `uv sync` → `uv run studio check`. Then, for the app,
Node.js and the `ui` build ([The app](#the-app)); for the desktop app, Rust and the C++
build tools ([The desktop app](#the-desktop-app)).

### 0. Sign in to GitHub (once per machine)

The repo is private, so `git clone` needs you to be signed in. Install the
GitHub CLI and sign in through your browser:

**macOS**

```sh
brew install gh        # needs Homebrew: https://brew.sh
gh auth login --web --git-protocol https
```

**Windows:** download the GitHub CLI from https://cli.github.com, then run the
same `gh auth login --web --git-protocol https` in a new terminal.

Answer **Yes** if it asks to authenticate Git with your GitHub credentials. Your
login is stored in the system keychain, never in the project.

### 1. Install uv (once per machine)

**macOS / Linux**

```sh
curl -LsSf https://astral.sh/uv/install.sh | sh
```

**Windows (PowerShell)**

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Open a new terminal afterwards so `uv` is on your PATH.

### 2. Get the code and install

```sh
git clone https://github.com/JackNaiper407/training-studio.git
cd training-studio
uv sync                     # add --extra tracking to also log runs to MLflow
```

`uv sync` creates `.venv/` (never committed; one per machine) and installs:

| Machine | PyTorch build | Training device |
|---|---|---|
| macOS (Apple Silicon) | default build | `mps` (Apple GPU) |
| Windows / Linux without NVIDIA | CPU build | `cpu` |
| Windows / Linux with NVIDIA | CPU build for now; CUDA option comes when first needed | `cuda` |

### 3. Check the machine

```sh
uv run studio check
uv run pytest
```

`studio check` prints the device it picked (`cuda` → `mps` → `cpu`, first one
available) and runs a quick test on it. The tests run on CPU, so they pass on any
machine; GPU tests skip themselves when there's no GPU.

### PCs that reset on restart

Some PCs (for example with **Reboot Restore**) put drive C: back to a saved snapshot at every
restart. Anything installed normally (uv, its Python, Node.js, the GitHub CLI) then disappears,
and the project's `.venv` stops working because the Python it uses is gone. The fix is to keep
every tool on a drive that isn't reset. The owner's Windows PC uses `D:\DevTools`; any kept
folder works.

**One-time setup** (PowerShell; nothing goes on C:):

```powershell
# uv
$env:UV_INSTALL_DIR="D:\DevTools\uv"; $env:UV_NO_MODIFY_PATH="1"
irm https://astral.sh/uv/install.ps1 | iex
# Node.js LTS and the GitHub CLI: download the Windows x64 .zip from https://nodejs.org/dist and
# https://github.com/cli/cli/releases, unpack to D:\DevTools\node and D:\DevTools\gh
```

Then create `D:\DevTools\devtools-env.ps1`, which puts the tools on PATH and keeps uv's Python,
caches and the GitHub CLI's settings on D: for the current window:

```powershell
$env:PATH = "D:\DevTools\uv;D:\DevTools\node;D:\DevTools\gh\bin;" + $env:PATH
$env:UV_PYTHON_INSTALL_DIR = "D:\DevTools\uv-python"   # uv's Python on D:, so .venv keeps working
$env:UV_CACHE_DIR = "D:\DevTools\uv-cache"
$env:UV_PYTHON_PREFERENCE = "only-managed"
$env:npm_config_cache = "D:\DevTools\npm-cache"
$env:GH_CONFIG_DIR = "D:\DevTools\gh-config"
```

(The owner's PC also has `devtools-env.cmd` with the same settings for `cmd.exe`.) Load the script,
then `uv sync` in the project as usual; the `.venv` it makes keeps working after restarts.

**After each restart**, in each new PowerShell window:

```powershell
Set-ExecutionPolicy -Scope Process Bypass -Force; . D:\DevTools\devtools-env.ps1
gh auth login --web -h github.com -p https     # once per restart: the sign-in is stored on C:
```

`Set-ExecutionPolicy -Scope Process` allows scripts in this window only; Windows blocks `.ps1`
files by default and the change isn't kept. The GitHub sign-in is kept in Windows' credential store
(on C:), not in a file on D:, so it's redone after a restart (one click in the browser).
`gh auth setup-git` would write to the global git config, which is on C: too, so push with a
one-off setting instead:

```powershell
git -c credential.helper= -c "credential.helper=!gh auth git-credential" push
```

**Not possible on such a PC:** installing the Visual Studio Build Tools (6 GB, and gone at the
next restart), so the Windows desktop app is built elsewhere (see [The desktop app](#the-desktop-app)).

## Train a model

### 1. Get a dataset

Two tasks can be trained so far: **object detection** (boxes; COCO JSON) and **image
classification** (one label per image; a folder per class).

**Object detection (COCO JSON).** The runner reads the layout that Roboflow and most
labeling tools export:

```
data/smoking/
  train/   _annotations.coco.json + images
  valid/   _annotations.coco.json + images     (or val/)
  test/    _annotations.coco.json + images     (optional, but gives the honest score)
```

From **Roboflow Universe** (free account): open the dataset, check its **license**
(CC BY 4.0 or Public Domain are fine commercially; avoid anything "NC"), then
*Download Dataset → COCO → Download zip to computer*, and unzip it into `data/smoking/`.
Your own frames labelled in CVAT or Label Studio and exported as COCO work the same way.
`data/` is never committed.

**Image classification (folder per class).** One folder of images per class in each split,
the layout of Roboflow's *Folder Structure* export and torchvision's `ImageFolder`:

```
data/my-classes/
  train/   cat/*.jpg   dog/*.jpg
  valid/   cat/  dog/       (or val/ or validation/)
  test/    cat/  dog/       (optional, but gives the honest score)
```

Hugging Face models (ViT, DINOv2, ...) use the `hf` plug-in; timm models (EfficientNet,
ResNet, ...) use the `timm` plug-in. Both resize images to a square (224 by default), and
the trained model keeps its exact preprocessing so prediction and ONNX export match it.

Check it (the format is detected from the folder layout):

```sh
uv run studio data check data/smoking
```

### 2. Train

```sh
uv run studio config check configs/examples/smoking-rtdetr.yaml   # optional: see the resolved settings
uv run studio train configs/examples/smoking-rtdetr.yaml
```

The first run downloads the pretrained model from Hugging Face (about 80 MB). Each run gets a folder:

```
runs/<name>-<date>-<time>/
  model/            best epoch (lowest validation loss): weights + preprocessing
  eval.json         scores on the test split, overall and per class (detection: mAP50, mAP50-95,
                    Precision, Recall; classification: Accuracy, F1 (macro), Precision, Recall)
  analysis.json     classification only: confusion matrix and every test image's answer
  run.json          status, device, settings, license, library versions, timings
  metrics.jsonl     training and validation loss per step
  config.yaml       the config, to re-run it
  LICENSE-NOTE.txt  the model's and dataset's licenses and the resulting class
  checkpoints/      one per epoch while training (for --resume); removed when the run finishes
```

**If training stops partway** (power cut, crash, Ctrl+C, the laptop's battery running out),
continue it from the last finished epoch instead of starting over:

```sh
uv run studio train --resume runs/<name>-<date>-<time>
```

It continues in the same folder with the same settings and the same `subset` images. At
most the epoch that was in progress is lost. A checkpoint left half-written by a power cut
is detected, renamed to `broken-checkpoint-N`, and the one before it is used. A run that
already finished, or that another `studio train` process is still training, isn't resumed.
On a laptop, set Windows/macOS to never sleep while training: sleep pauses the run.

Where to train: a Mac with Apple Silicon uses its GPU (`mps`) and is fine for a few
thousand images. A CPU-only laptop is far too slow for a full run (roughly 2.7 s per
image per epoch on a 2-core laptop CPU); use a Mac, an NVIDIA machine, or Kaggle (Step 6).

**Quick test on a slow machine:** `configs/examples/smoking-quick-test.yaml` trains on
300 random training images for 10 epochs with the backbone frozen (about 1.5–2 hours on a
2-core CPU). It proves the pipeline on real images and gives a first, modest score:

```sh
uv run studio train configs/examples/smoking-quick-test.yaml
```

Any config can do this with `subset:` — a number of training images (`subset: 300`) or a
fraction (`subset: 0.25`). Validation and test images are never cut, so scores stay
comparable with full runs, and the same `seed` always picks the same images.

**MLflow (optional):** after `uv sync --extra tracking`, every run is also logged to
MLflow (`mlflow.db` in the folder you run from). Browse and compare runs with
`uv run mlflow ui --backend-store-uri sqlite:///mlflow.db`. Set `MLFLOW_TRACKING_URI`
to use a shared MLflow server instead.

### 3. Use the model: predict and export

Run a trained model on an image, a folder of images, or a video (classification models:
images only; you get each image's top answers in `classifications.json`):

```sh
uv run studio predict runs/<run> --input photo.jpg
uv run studio predict runs/<run> --input camera.mp4
```

For a video you get, in `runs/<run>/predictions/<video>-<time>/`:

```
<video>-annotated.mp4     the video with boxes, and a red "DETECTED" banner during an alert
<video>-segments.json     alert time ranges, e.g. 00:12.00 -> 00:19.40, plus ranges per class
<video>-detections.jsonl  every checked frame's detections
```

How alerts work: about 5 frames per second are checked (`--rate`). An alert needs at least
5 hits in the last 10 checked frames (`--min-hits`, `--window`), so one wrong frame doesn't
raise it. Its start and end are the first and last hit, not delayed by the smoothing.
Which classes raise an alert comes from the dataset's `alert_classes` in the registry
(for smoking: `cigarette` and `smoking`, not `not_smoking`); override with
`--alert cigarette,smoking`. `--conf 0.5` is the minimum score for a box.

See where a model goes wrong, image by image (the app's Evaluate screen does this for you):

```sh
uv run studio evaluate runs/<run>
```

It runs the model over the test images and writes `runs/<run>/analysis.json`: a confusion
matrix (true class vs. what the model said, plus "missed" and "false alarm" for detection) and
every image's mistakes, worst first. The app starts this automatically when a detection training
finishes; classification trainings write it as part of their test scoring.

Export for deployment (ONNX runs on CPUs, NVIDIA GPUs and edge devices, without PyTorch):

```sh
uv run studio export runs/<run> --format onnx
uv run studio predict runs/<run>/export/onnx --input camera.mp4   # check the exported model
```

The bundle in `runs/<run>/export/onnx/` holds `model.onnx`, `studio-onnx.json` (labels,
input size, preprocessing), `LICENSE-NOTE.txt` and a `README.txt`. The export compares the
ONNX model with the original and refuses to finish if they disagree. A model whose license
class isn't green is only exported with `--accept-license`. The ONNX version resizes images
with Pillow rather than PyTorch, so scores can differ by a few hundredths at most.

The annotated video uses the `mp4v` codec: it plays in VLC and most players, but some
browsers need it converted to H.264 first.

### 4. Train on a free GPU: Kaggle or Colab

A machine without a fast GPU can send training elsewhere. Pick the compute on the Train screen,
or set `compute:` in a config.

**Kaggle (the app runs it for you).** About 30 free GPU hours a week. Once per machine:

```sh
uv sync --extra kaggle        # the Kaggle command-line tool (optional: not in the default install)
uv run kaggle auth login      # opens kaggle.com in your browser; nothing to paste into the app
```

Kaggle also needs a verified phone number on your account before it gives notebooks a GPU or
internet access. Then choose **Kaggle** on the Train screen and press Start. The app:

- uploads the dataset once, as a **private** Kaggle dataset named after its contents
  (the same data is reused by later runs);
- runs each session as a **private** Kaggle notebook (`studio-<run>-s1`, `-s2`, ...) with progress,
  loss and log shown on the run page as usual (checked once a minute);
- ends each session itself after 11 hours (Kaggle stops them at 12) with a checkpoint, and starts
  the next session from it, up to 3 sessions per run (both set on the Kaggle compute entry);
- brings the run folder back to `runs/` when it's done, so Evaluate, Try it and Export work here.

Kaggle can't stop a running session from outside: **Stop** lets the current session run to its
end and starts no new one; **Force stop** deletes that session's notebook (its work is lost).
Closing the app doesn't stop a Kaggle run; after restarting, **Resume** picks it up again.

**Colab (you run it).** Colab's free tier doesn't allow remote control, so the app writes a
notebook instead: choose **Colab notebook** on the Train screen and press *Download Colab notebook*
(or `uv run studio colab config.yaml`). Open it at colab.research.google.com and follow its first
cell. It keeps the run folder on your Google Drive, so if Colab disconnects, *Run all* again
continues from the last checkpoint. At the end it downloads `<run>.zip`; bring it back with
**Runs > Import a run** or:

```sh
uv run studio import-run my-run.zip    # into runs/, pointed at this machine's copy of the dataset
```

### 5. Fewer false alarms: check alerts, train on them, measure on video

Scores on test images don't show false alarms on real footage. The app has a loop for that:

1. **Try it:** run the model on a real video, then mark each alert **Correct** or **False alarm**.
   A false alarm saves up to 12 of its frames as *hard negatives* (pictures of what is **not** a
   detection) in `data/hard-negatives/<dataset>/`. Add moments it missed under *Moments it missed*.
2. **Use as a test video** (once every alert is checked): the video, with its real moments, goes to
   `data/video-tests/<dataset>/`.
3. **Evaluate → Video test:** false alarms per hour and real moments caught, per video, and other
   alert settings (minimum score, hits needed) tried on the same frames. **Use for this model** keeps
   the suggested settings; Try it and `studio predict` then use them.
4. **Train:** tick *Add N frames from your false alarms*, train again, and run the video test on the
   new run to see whether it helped. In a config file this is:

   To train only the classes you care about (e.g. leave out `not_smoking`), untick the others under
   *Classes to train*, or in a config: `classes: [cigarette, smoking]`. Images that only had the
   other classes stay in training as pictures with nothing to find.

   ```yaml
   extra_train:
     - {path: data/hard-negatives/smoking, license: "Frames from your own videos", lic: grey}
   ```

From a terminal: `uv run studio video-test runs/<run>`. Hard negatives come from your own videos,
so they are marked grey (license unknown) until you change `lic` in their `studio-dataset.json`;
a model trained with them asks for confirmation before export.

### 6. Improve a trained model with more data

Train on the old data **and** the new data together: a model trained on new data alone forgets
what it knew.

- **Train more from this model** (on a finished run's page) starts a new training from that
  run's trained model, with the same data and classes and a shorter, gentler training (15 epochs,
  a lower learning rate). Under **Also train on**, tick the extra datasets to mix in (add a
  dataset first on the Data screen). Their class names must match (`smoking`, `cigarette`); only
  their training images are used, so the test scores stay comparable.
- In a config: `start_from: runs/<run>` and `extra_train: [{path: data/<folder>, license: ..., lic: ...}]`.

Compare the new run with the old one on **Compare** and on **Evaluate → Video test**.

### 7. Make a new dataset by merging others

**Data → Merge datasets**: name it, list its classes (e.g. `cigarette, smoking`), add the source
datasets (and your hard negatives), and choose what each source class becomes:

- one of the new classes (e.g. `cig` → `cigarette`, `smoker` → `smoking`);
- **Remove boxes, keep image**: for classes that truly aren't a detection (`not_smoking`, `person`);
  the image then teaches the model what isn't one;
- **Skip these images**: for things that might look like one (`vape`).

Guesses are filled in; check them. The preview shows images and boxes per split before anything
is written. Each source keeps its own train / valid / test split, so test images are never
trained on. The result is a normal dataset in `data/<id>/` (images are hard links, so it takes
almost no space) with `recipe.json` and `ATTRIBUTION.txt` (credit for CC BY sources). Use
**Rebuild or change** after a source gets new images, and **Download .zip** (COCO JSON) to use the
dataset elsewhere. From a terminal:

```sh
uv run studio data build recipe.json --dry-run   # see what it would contain
uv run studio data build recipe.json
```

## The app

The app's screens run in your browser and talk to the backend on this machine.

**Once per machine**, install [Node.js](https://nodejs.org) 20 or newer (LTS), then build the screens:

```sh
cd ui
npm install
npm run build
cd ..
```

Do the build again after pulling changes to `ui/`.

**Every time:**

```sh
uv run studio serve --open
```

This starts the backend and opens **http://127.0.0.1:8765** in your browser. Press Ctrl+C
in the terminal to stop it (running trainings stop cleanly and can be resumed).

What works now:

- **Train:** pick the task, dataset, model and compute; choose a preset or change settings
  (the form comes from the plug-in's settings in the registry); see the time, memory, cost
  and license estimate; start.
- **Runs:** every run, including those started with `studio train` from a terminal.
  A run's page shows live progress, time left, the loss chart and the log, with **Stop**,
  **Resume** and **Duplicate** (start a new run from its settings), and its test scores
  per class when it finishes.
- **Data:** each dataset's real contents (images and boxes per split, class balance),
  automatic warnings (few images, imbalanced classes, license), a preview of images with
  their boxes, and **Add a dataset** from a folder on this machine.
- **Evaluate:** a finished run's test scores, recall and precision per class, the confusion
  matrix, and a gallery of its mistakes (missed, false alarm, wrong class), worst first.
- **Compare:** up to four runs side by side, with the settings that differ highlighted.
- **Try it:** upload an image or a video. Images come back with boxes; videos come back
  with the alert time ranges on a timeline (click one to jump there), plus downloads of the
  annotated video and the time ranges.
- **Export:** ONNX, with the license check (models that aren't commercial-safe ask you to
  confirm), the matching terminal command, and a **Download .zip** of the bundle.
- **Compute:** this machine's real hardware, the other backends, and **Add a backend**
  (its form comes from the adapter's fields). Kaggle runs jobs once you're signed in (see
  section 4 above); Colab gives you a notebook to run; cloud comes later.
- **Plug-in registry:** every entry by kind, and adding one as JSON, checked before saving.

Short jobs (predictions, mistake analysis, exports) run right away, even while a long
training is going; trainings still run one at a time.

**Working on the screens** (live reload): keep `uv run studio serve` running, and in a
second terminal run `npm run dev` in `ui/`, then open http://localhost:5173.
`npm test` runs the UI tests.

## The desktop app

> **Work in progress (Step 7):** first built on macOS (Apple Silicon) on 20 Dec 2026. The Windows
> build hasn't been done yet (the Windows dev PC can't keep the C++ build tools; see
> [PCs that reset on restart](#pcs-that-reset-on-restart)), so treat the Windows steps as untested.

The same screens in their own window, with no browser or terminal: the app starts the
backend for this project folder, shows the screens, and when you close the window it
stops the backend cleanly (trainings on this machine save a checkpoint so you can resume;
Kaggle runs keep going). If `studio serve` is already running for this project, the app
uses it and leaves it running.

**Once per machine**, on top of the [checklist](#setting-up-a-new-machine-checklist):

- **Windows:** install Rust (https://rustup.rs, run `rustup-init.exe`, accept the defaults)
  and Visual Studio Build Tools with "Desktop development with C++". Install the Build
  Tools first: without them the Rust installer offers to install the full Visual Studio.
  WebView2 is already part of Windows 10 and 11.
- **macOS:** `xcode-select --install`, then
  `curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh`.

**Build it** (the screens must be built first, see [The app](#the-app)):

```sh
cd desktop
npm install
npm run build
```

The first build downloads and compiles about 400 Rust packages, so it takes a while
(about 15–25 minutes on a 2-core laptop); later builds take a minute or two. You get:

| | App | Installer |
|---|---|---|
| Windows | `desktop/src-tauri/target/release/training-studio.exe` | `desktop/src-tauri/target/release/bundle/nsis/*-setup.exe` |
| macOS | `desktop/src-tauri/target/release/bundle/macos/Training Studio.app` | `desktop/src-tauri/target/release/bundle/dmg/*.dmg` |

`npm run dev` in `desktop/` runs it without the release build (faster to compile, with a
console for messages).

**How it finds things:**

- **The project folder:** the app looks in `STUDIO_PROJECT_DIR`, then in its settings file
  `desktop.json`, then in the folders around the app itself. A build inside the project
  finds it on its own and writes it to `desktop.json`, so an installed copy finds it too.
  The settings file is in `%APPDATA%\io.github.jacknaiper407.trainingstudio\` on Windows
  and `~/Library/Application Support/io.github.jacknaiper407.trainingstudio/` on macOS.
- **uv:** on your PATH, or in its usual install folders; set `STUDIO_UV` to its full path if
  it's somewhere else.
- **Python isn't inside the app (yet):** the app runs `uv run studio serve` in the project,
  so the project and its `uv sync` must be on the machine. The first start can take a minute
  or two if packages need installing.
- **Backend log:** `.studio/desktop-backend.log` in the project. If the backend can't start,
  the window shows the error and the end of this log.

## The backend API (what the app's screens use)

```sh
uv run studio serve
```

Then open **http://127.0.0.1:8765/docs** for interactive API docs: every endpoint can be
tried from the browser. Press Ctrl+C to stop the server.

What it offers:

| Endpoint | What for |
|---|---|
| `GET /api/system`, `GET /api/compute` | this machine's real hardware; which compute can run jobs |
| `GET /api/registry`, `POST /api/registry/{kind}` | read the registry; validate and add an entry |
| `GET /api/datasets`, `GET /api/datasets/{id}/check` | datasets, and what's actually in their folders |
| `POST /api/config/check`, `POST /api/estimate` | check a run config; time, memory, cost and license estimates |
| `POST /api/runs`, `GET /api/runs`, `GET /api/runs/{id}` | start (queue) a run, list runs, run details |
| `POST /api/runs/{id}/stop`, `POST /api/runs/{id}/resume` | stop (after saving a checkpoint) and continue |
| `GET /api/runs/{id}/events` | live progress (Server-Sent Events): status, loss, log lines |
| `GET /api/runs/{id}/metrics`, `/logs`, `/eval` | loss history, log, scores |
| `GET /api/compare?ids=a,b` | runs side by side, with the settings that differ |
| `POST /api/runs/{id}/export` | export a finished run (asks for license confirmation when needed) |
| `GET /api/jobs/{id}/feedback`, `PUT .../feedback/alert`, `PUT .../feedback/missed` | check a video prediction's alerts (false alarms become hard negatives) |
| `POST /api/jobs/{id}/test-video`, `GET /api/video-tests/{dataset}` | keep a checked video as a test video; list them |
| `POST /api/runs/{id}/video-test`, `GET /api/runs/{id}/video-test`, `PUT /api/runs/{id}/alert-settings` | run and read the video test; keep alert settings for the model |

How it behaves:

- **Each job runs as its own `studio` process** on "This machine", one training at a time;
  others wait in a queue (`.studio/jobs.db`). A crash in training can't take the server down.
- **Stop** saves a checkpoint at the current step, so **Resume** loses nothing.
- **Closing the server** stops running trainings the same way; resume them later.
- **Runs started from the command line** show up too, and so do runs a power cut ended
  (as "stopped", ready to resume).
- **Estimates** learn from your finished runs on the same machine; until then they're rough.
- **It listens on this machine only** and has no login. Don't start it with `--host 0.0.0.0`
  on a network you don't trust.

Kaggle runs jobs once you've signed in (section 4 above); cloud compute is listed but can't run
jobs yet.

### Working from two machines

Commit and push on one machine, then `git pull` and `uv sync` on the other.
Datasets, model weights and run outputs are never committed (see `.gitignore`).

Every machine should work from a `git clone` of the repo. If one can't push (no GitHub sign-in
there), send its commits as patches and apply them on a machine that can:

```sh
git format-patch origin/main -o patches/        # on the machine with the changes
git checkout -b changes-from-other-machine       # on the receiving machine
git am -3 patches/*.patch
uv run pytest                                   # then merge into main and push
```
