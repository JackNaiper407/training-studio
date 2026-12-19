"""Resuming a run that stopped partway (power cut, crash, Ctrl+C, a Kaggle session running out).

Training saves a checkpoint at the end of every epoch (model weights, optimizer, learning-rate schedule, random
state, step counter). `studio train --resume RUN_FOLDER` picks the newest checkpoint that is complete and carries on
from there, so the most that is lost is the epoch that was in progress.

A checkpoint being written when the power went off can be incomplete. Such a checkpoint is renamed to
`broken-checkpoint-N` (kept for inspection, ignored by training) and the one before it is used.
"""

from __future__ import annotations

import json
import os
import re
import struct
import zipfile
from pathlib import Path
from typing import Callable

CHECKPOINT = re.compile(r"^checkpoint-(\d+)$")


class RunBusy(RuntimeError):
    """Another `studio train` process is using this run folder right now."""


def checkpoint_step(path: Path) -> int:
    m = CHECKPOINT.match(path.name)
    return int(m.group(1)) if m else -1


def _safetensors_ok(path: Path) -> bool:
    """A .safetensors file is an 8-byte header length, a JSON header, then the data. A file cut short by a power
    failure is shorter than its header says, which this catches without reading the weights."""
    try:
        size = path.stat().st_size
        with path.open("rb") as f:
            (n,) = struct.unpack("<Q", f.read(8))
            if n <= 0 or 8 + n > size:
                return False
            header = json.loads(f.read(n))
        end = max((v["data_offsets"][1] for k, v in header.items() if k != "__metadata__"), default=0)
        return size == 8 + n + end
    except (OSError, ValueError, KeyError, TypeError, struct.error):
        return False


def _torch_file_ok(path: Path) -> bool:
    """torch.save writes a zip file whose directory is at the end, so a cut-short file can't be opened."""
    try:
        with zipfile.ZipFile(path) as z:
            return bool(z.namelist())
    except (OSError, zipfile.BadZipFile):
        return False


def checkpoint_problem(path: Path) -> str | None:
    """None if the checkpoint looks complete, otherwise what's wrong with it."""
    try:
        json.loads((path / "trainer_state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "trainer_state.json is missing or unreadable"
    weights = sorted(path.glob("*.safetensors"))
    if not weights and not list(path.glob("pytorch_model*.bin")):
        return "no model weights"
    for w in weights:
        if not _safetensors_ok(w):
            return f"{w.name} is incomplete"
    for name in ("optimizer.pt", "scheduler.pt"):
        if not (path / name).exists():
            return f"{name} is missing"
        if not _torch_file_ok(path / name):
            return f"{name} is incomplete"
    return None


def find_checkpoint(ckpt_dir: Path, log: Callable[[str], None] = print) -> Path | None:
    """The newest complete checkpoint in `ckpt_dir`, or None if there is none (then training starts over).
    Incomplete ones are renamed to broken-checkpoint-N so training's own clean-up never touches them."""
    if not ckpt_dir.is_dir():
        return None
    found = sorted((p for p in ckpt_dir.iterdir() if p.is_dir() and CHECKPOINT.match(p.name)),
                   key=checkpoint_step, reverse=True)
    for ckpt in found:
        problem = checkpoint_problem(ckpt)
        if problem is None:
            return ckpt
        target = ckpt.with_name("broken-" + ckpt.name)
        n = 1
        while target.exists():
            n += 1
            target = ckpt.with_name(f"broken{n}-{ckpt.name}")
        ckpt.rename(target)
        log(f"! {ckpt.name} can't be used ({problem}); moved to {target.name}. Trying the one before it.")
    return None


def trim_metrics(path: Path, last_step: int) -> None:
    """Drop metric rows logged after `last_step`: training repeats those steps, and the file shouldn't list them
    twice."""
    if not path.exists():
        return
    keep = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            step = json.loads(line).get("step")
        except ValueError:
            continue  # a half-written last line from the power cut
        if step is None or step <= last_step:
            keep.append(line)
    path.write_text("".join(f"{line}\n" for line in keep), encoding="utf-8")


class RunLock:
    """Stops two processes training into the same run folder (for example `--resume` while the run is still
    going). The operating system releases the lock when the process ends, also after a crash or a power cut, so a
    stale lock can't block a resume."""

    def __init__(self, run_dir: Path):
        self.path = run_dir / ".lock"
        self._f = None

    def acquire(self) -> "RunLock":
        f = self.path.open("a+")
        try:
            if os.name == "nt":
                import msvcrt

                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            f.close()
            raise RunBusy(f"{self.path.parent} is being trained by another process right now. "
                          "Wait for it to finish or stop it first.") from None
        self._f = f
        return self

    def release(self) -> None:
        if self._f is None:
            return
        try:
            if os.name == "nt":
                import msvcrt

                self._f.seek(0)
                msvcrt.locking(self._f.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._f.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        self._f.close()
        self._f = None

    def __enter__(self) -> "RunLock":
        return self.acquire()

    def __exit__(self, *exc) -> None:
        self.release()


def run_is_busy(run_dir: Path) -> bool:
    """True while some process holds the run's lock (is training into it). Used by the backend to tell a run that
    is still going (started from the command line, or before a backend restart) from one a power cut ended."""
    if not (Path(run_dir) / ".lock").exists():
        return False
    try:
        RunLock(Path(run_dir)).acquire().release()
    except RunBusy:
        return True
    return False
