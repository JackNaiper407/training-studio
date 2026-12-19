"""Dataset readers (framework-agnostic). Each format has a module with summarize / load_split / find_split;
this picks the right one, so the runner and backend never hard-code a format.

Format names match the registry's task formats (registry/tasks.json) and datasets[].format.
"""

from __future__ import annotations

from pathlib import Path
from types import ModuleType

from studio.data.coco import ANNOTATION_FILES, SPLIT_FOLDERS, DataError, DatasetSummary

__all__ = ["DataError", "DatasetSummary", "READERS", "SUPPORTED_FORMATS", "reader", "summarize", "detect_format"]


def _coco() -> ModuleType:
    from studio.data import coco

    return coco


def _folders() -> ModuleType:
    from studio.data import folders

    return folders


READERS = {"COCO JSON": _coco, "Folder per class": _folders}
SUPPORTED_FORMATS = set(READERS)


def reader(fmt: str) -> ModuleType:
    if fmt not in READERS:
        raise DataError([f"dataset format '{fmt}' can't be read yet; supported: {sorted(READERS)}"])
    return READERS[fmt]()


def detect_format(root: str | Path) -> str | None:
    """Guess a folder's format: COCO annotation files in train/, or one folder of images per class."""
    root = Path(root)
    for folder in SPLIT_FOLDERS["train"]:
        if any((root / folder / a).is_file() for a in ANNOTATION_FILES):
            return "COCO JSON"
    if _folders().find_split(root, "train") is not None:
        return "Folder per class"
    return None


def summarize(root: str | Path, fmt: str | None = None, check_files: bool = True) -> DatasetSummary:
    """Check and describe a dataset folder in format `fmt` (None: detect it). Raises DataError."""
    fmt = fmt or detect_format(root)
    if fmt is None:
        if not Path(root).is_dir():
            raise DataError([f"dataset folder not found: {root}"])
        raise DataError([f"{root}: not a dataset folder I can read: expected train/ with COCO JSON annotations "
                         f"({ANNOTATION_FILES[0]}), or train/<class>/ folders of images"])
    summary = reader(fmt).summarize(root, check_files=check_files)
    summary.format = fmt
    return summary
