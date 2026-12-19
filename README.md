# Training Studio

A plug-in based app for training and evaluating any ML model, desktop first.

Start with CLAUDE.md: it has the full context, decisions and build plan.

- prototype/index.html: clickable UX prototype (open in a browser)
- notebooks/: working RT-DETRv2 smoking-detection notebook (reference)
- registry/: seed registry data (tasks, plug-ins, models, compute)
- studio/: the Python package: `core/` (registry, licenses, run configs), `data/` (dataset readers), `eval/` (scoring), `plugins/` (framework plug-ins), `runner/` (training runner), and the `studio` command
- configs/examples/: sample run configs
- docs/design-chat-history.txt: the planning conversation this project came from

## Setup

Works on Windows, macOS and Linux, with or without a GPU. The project uses
[uv](https://docs.astral.sh/uv/), which installs the right Python (3.12) and the
right PyTorch build for each machine from one lockfile (`uv.lock`).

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

## Train a model

### 1. Get a dataset (COCO JSON)

The runner reads the layout that Roboflow and most labeling tools export:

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

Check it:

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
  eval.json         mAP50, mAP50-95, Precision, Recall (overall and per class) on the test split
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

### Working from two machines

Commit and push on one machine, then `git pull` and `uv sync` on the other.
Datasets, model weights and run outputs are never committed (see `.gitignore`).
