"""Read image classification datasets laid out as one folder per class (the "Folder per class" format; Roboflow's
"Folder Structure" export and torchvision's ImageFolder use it):

    my-dataset/
      train/  cat/ *.jpg   dog/ *.jpg
      valid/  cat/ ...     dog/ ...       ("val" or "validation" also work)
      test/   cat/ ...     dog/ ...       (optional, but needed for an honest score)

Framework-agnostic: no torch here, so the backend can use it to show dataset stats.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from studio.data.coco import SPLIT_FOLDERS, DataError, DatasetSummary

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


@dataclass
class FolderSplit:
    name: str                          # train | valid | test
    folder: Path
    items: list[tuple[str, str]]       # (path relative to `folder`, e.g. "cat/001.jpg", class name)

    def image_path(self, rel: str) -> Path:
        return self.folder / rel

    @property
    def classes(self) -> list[str]:
        return sorted({c for _, c in self.items})


def find_split(root: str | Path, split: str) -> Path | None:
    """The split's folder, if it has at least one class folder with images."""
    root = Path(root)
    for name in SPLIT_FOLDERS[split]:
        folder = root / name
        if folder.is_dir() and any(_images(d) for d in folder.iterdir() if d.is_dir()):
            return folder
    return None


def _images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def load_split(root: str | Path, split: str) -> FolderSplit:
    folder = find_split(root, split)
    if folder is None:
        names = " or ".join(f"{f}/" for f in SPLIT_FOLDERS[split])
        raise DataError([f"no '{split}' split in {root}: expected {names} with one folder of images per class"])
    items = [(f"{d.name}/{p.name}", d.name) for d in sorted(folder.iterdir()) if d.is_dir() for p in _images(d)]
    return FolderSplit(split, folder, items)


def take_subset(split: FolderSplit, subset: int | float | None, seed: int) -> FolderSplit:
    """A random sample of the split's images (a count, or a fraction < 1). Same seed, same images."""
    if subset is None:
        return split
    n = subset if isinstance(subset, int) else max(1, round(len(split.items) * subset))
    if n >= len(split.items):
        return split
    return FolderSplit(split.name, split.folder, random.Random(seed).sample(split.items, n))


def summarize(root: str | Path, check_files: bool = True) -> DatasetSummary:
    """Check a dataset folder and describe it. Raises DataError if it can't be trained on.
    `check_files` is accepted for the same call as the COCO reader; listing the folders already finds the files."""
    root = Path(root)
    if not root.is_dir():
        raise DataError([f"dataset folder not found: {root}"])
    problems: list[str] = []
    splits: dict[str, FolderSplit] = {}
    for name in SPLIT_FOLDERS:
        if find_split(root, name) is None:
            if name != "test":
                problems.append(f"no '{name}' split (expected a {'/'.join(SPLIT_FOLDERS[name])} folder with one "
                                "folder of images per class)")
            continue
        splits[name] = load_split(root, name)
    if problems:
        raise DataError(problems)

    summary = DatasetSummary(root)
    train_classes = splits["train"].classes
    if len(train_classes) < 2:
        raise DataError([f"the train split has {len(train_classes)} class folder(s); classification needs at least 2"])
    for name, s in splits.items():
        per_class = Counter(c for _, c in s.items)
        summary.splits[name] = {"images": len(s.items), "classes": len(per_class)}
        unknown = sorted(set(per_class) - set(train_classes))
        if unknown:
            summary.warnings.append(f"{name}: has classes that aren't in train ({', '.join(unknown)}); "
                                    "the model can't learn them")
        missing = sorted(set(train_classes) - set(per_class))
        if name != "train" and missing:
            summary.warnings.append(f"{name}: no images of {', '.join(missing)}, so they aren't checked there")
    counts = Counter(c for _, c in splits["train"].items)
    summary.classes = {c: counts[c] for c in train_classes}

    if "test" not in splits:
        summary.warnings.append("no test split: the final score will use the validation split, which is optimistic")
    n_train = summary.splits["train"]["images"]
    if n_train < 500:
        summary.warnings.append(f"only {n_train} training images; 500+ usually gives a much better model")
    c = [v for v in summary.classes.values() if v > 0]
    if len(c) > 1 and max(c) > 3 * min(c):
        summary.warnings.append("classes are imbalanced (more than 3x difference); the rarer ones may be missed more")
    return summary
