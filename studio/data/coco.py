"""Read COCO JSON detection datasets, in the folder layout Roboflow and most labeling tools export:

    my-dataset/
      train/  _annotations.coco.json + images
      valid/  _annotations.coco.json + images     ("val" or "validation" also work)
      test/   _annotations.coco.json + images     (optional, but needed for an honest score)

Framework-agnostic: no torch or transformers here, so the UI/backend can use it to show dataset stats.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

SPLIT_FOLDERS: dict[str, tuple[str, ...]] = {
    "train": ("train",),
    "valid": ("valid", "val", "validation"),
    "test": ("test",),
}
ANNOTATION_FILES = ("_annotations.coco.json", "annotations.json", "_annotations.json")


class DataError(Exception):
    """The dataset is missing, unreadable or not in the expected layout. `problems` lists every one."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("Dataset problem:\n  - " + "\n  - ".join(problems))


@dataclass
class CocoSplit:
    name: str                      # train | valid | test
    folder: Path
    images: list[dict[str, Any]]   # COCO image records (id, file_name, width, height)
    annotations: dict[int, list[dict[str, Any]]]  # image id -> its annotations
    categories: list[dict[str, Any]]

    def image_path(self, image: dict[str, Any]) -> Path:
        return self.folder / image["file_name"]

    @property
    def box_count(self) -> int:
        return sum(len(a) for a in self.annotations.values())


@dataclass
class LabelMap:
    """Training labels 0..n-1 for the categories that actually have boxes.

    Roboflow exports add an empty "parent" category (e.g. id 0 named after the project);
    it has no boxes, so it's dropped here (CLAUDE.md §7).
    """

    coco_to_index: dict[int, int]
    names: list[str]

    @property
    def id2label(self) -> dict[int, str]:
        return dict(enumerate(self.names))

    @property
    def label2id(self) -> dict[str, int]:
        return {n: i for i, n in enumerate(self.names)}


@dataclass
class DatasetSummary:
    root: Path
    splits: dict[str, dict[str, int]] = field(default_factory=dict)  # split -> {images, boxes, empty}
    classes: dict[str, int] = field(default_factory=dict)            # class -> boxes in train
    dropped_categories: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    format: str = "COCO JSON"


def find_split(root: str | Path, split: str) -> Path | None:
    """The folder holding `split`'s annotation file, or None if the split isn't there."""
    root = Path(root)
    for folder in SPLIT_FOLDERS[split]:
        for ann in ANNOTATION_FILES:
            if (root / folder / ann).is_file():
                return root / folder / ann
    return None


def load_split(root: str | Path, split: str) -> CocoSplit:
    ann_file = find_split(root, split)
    if ann_file is None:
        names = " or ".join(f"{f}/" for f in SPLIT_FOLDERS[split])
        raise DataError([f"no '{split}' split in {root}: expected {names} with one of {list(ANNOTATION_FILES)}"])
    try:
        data = json.loads(ann_file.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise DataError([f"{ann_file}: can't read it as JSON ({e})"]) from None

    problems = [f"{ann_file.name} in {split}: missing '{k}'" for k in ("images", "annotations", "categories")
                if not isinstance(data.get(k), list)]
    if problems:
        raise DataError(problems)

    by_image: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for a in data["annotations"]:
        by_image[a["image_id"]].append(a)
    return CocoSplit(split, ann_file.parent, data["images"], dict(by_image), data["categories"])


def take_subset(split: CocoSplit, subset: int | float | None, seed: int) -> CocoSplit:
    """A random sample of the split's images: `subset` images (int) or that fraction of them (float < 1).

    Same seed, same images. Returns the split unchanged when subset is None or covers every image.
    """
    if subset is None:
        return split
    n = subset if isinstance(subset, int) else max(1, round(len(split.images) * subset))
    if n >= len(split.images):
        return split
    import random

    images = random.Random(seed).sample(split.images, n)
    keep = {img["id"] for img in images}
    anns = {k: v for k, v in split.annotations.items() if k in keep}
    return CocoSplit(split.name, split.folder, images, anns, split.categories)


def keep_classes(split: CocoSplit, names: list[str] | None) -> CocoSplit:
    """The split with only boxes of the classes `names` (by name; a run config's `classes`). Images whose boxes
    were all of other classes stay, with nothing to find: the model learns those scenes aren't any of `names`.
    Raises DataError if a name isn't a class of the split."""
    if not names:
        return split
    used = {a["category_id"] for anns in split.annotations.values() for a in anns}
    present = {c["name"] for c in split.categories if c["id"] in used}
    missing = [n for n in names if n not in present]
    if missing and split.name == "train":
        raise DataError([f"classes: {missing} have no boxes in the train split; it has {sorted(present)}"])
    keep_ids = {c["id"] for c in split.categories if c["name"] in names}
    annotations = {k: kept for k, v in split.annotations.items() if (kept := [a for a in v if a["category_id"] in keep_ids])}
    categories = [c for c in split.categories if c["id"] in keep_ids]
    return CocoSplit(split.name, split.folder, split.images, annotations, categories)


def merge_extra(train: CocoSplit, extra_roots: list[str | Path]) -> tuple[CocoSplit, list[str]]:
    """The train split with the train images of other COCO folders added (`extra_train` in a run config).

    Classes are matched by name to the dataset's own; boxes of other classes are dropped. Images without boxes are
    kept: they are hard negatives. Returns (merged split, notes for the log). Raises DataError for a broken folder.
    """
    if not extra_roots:
        return train, []
    by_name = {c["name"]: c["id"] for c in train.categories}
    images = list(train.images)
    annotations = {k: list(v) for k, v in train.annotations.items()}
    next_image = max((img["id"] for img in images), default=0) + 1
    next_ann = max((a.get("id", 0) for anns in annotations.values() for a in anns), default=0) + 1
    notes: list[str] = []
    for root in extra_roots:
        extra = load_split(root, "train")
        names = {c["id"]: c["name"] for c in extra.categories}
        added = boxes = dropped = 0
        for img in extra.images:
            path = extra.image_path(img)
            if not path.is_file():
                raise DataError([f"{root}: image listed but not found: {img['file_name']}"])
            new_id = next_image
            next_image += 1
            # An absolute path: CocoSplit.image_path joins it onto the main folder, which keeps it as is.
            images.append({**img, "id": new_id, "file_name": str(path.resolve())})
            added += 1
            for a in extra.annotations.get(img["id"], []):
                cid = by_name.get(names.get(a["category_id"], ""))
                if cid is None:
                    dropped += 1
                    continue
                annotations.setdefault(new_id, []).append({**a, "id": next_ann, "image_id": new_id, "category_id": cid})
                next_ann += 1
                boxes += 1
        empty = sum(1 for img in extra.images if not extra.annotations.get(img["id"]))
        notes.append(f"Extra training images from {root}: {added} images ({empty} without boxes = hard negatives), "
                     f"{boxes} boxes" + (f", {dropped} boxes of classes the dataset doesn't have were left out"
                                         if dropped else ""))
    return CocoSplit(train.name, train.folder, images, annotations, train.categories), notes


def build_label_map(train: CocoSplit) -> LabelMap:
    used = {a["category_id"] for anns in train.annotations.values() for a in anns}
    cats = sorted((c for c in train.categories if c["id"] in used), key=lambda c: c["id"])
    if not cats:
        raise DataError([f"the train split ({train.folder}) has no labelled boxes"])
    return LabelMap({c["id"]: i for i, c in enumerate(cats)}, [c["name"] for c in cats])


def summarize(root: str | Path, check_files: bool = True) -> DatasetSummary:
    """Check a dataset folder and describe it. Raises DataError if it can't be trained on."""
    root = Path(root)
    if not root.is_dir():
        raise DataError([f"dataset folder not found: {root}"])

    problems: list[str] = []
    summary = DatasetSummary(root)
    splits: dict[str, CocoSplit] = {}
    for name in SPLIT_FOLDERS:
        if find_split(root, name) is None:
            if name != "test":
                problems.append(f"no '{name}' split (expected a {'/'.join(SPLIT_FOLDERS[name])} folder "
                                f"with {ANNOTATION_FILES[0]})")
            continue
        try:
            splits[name] = load_split(root, name)
        except DataError as e:
            problems += e.problems
    if problems:
        raise DataError(problems)

    labels = build_label_map(splits["train"])
    summary.dropped_categories = [f'{c["name"]} (id {c["id"]})' for c in splits["train"].categories
                                  if c["id"] not in labels.coco_to_index]

    for name, s in splits.items():
        boxes = [a for anns in s.annotations.values() for a in anns if a["category_id"] in labels.coco_to_index]
        empty = sum(1 for img in s.images if not s.annotations.get(img["id"]))
        summary.splits[name] = {"images": len(s.images), "boxes": len(boxes), "empty": empty}
        if check_files:
            missing = [img["file_name"] for img in s.images if not s.image_path(img).is_file()]
            if missing:
                problems.append(f"{name}: {len(missing)} image file(s) listed but not found, e.g. {missing[0]}")
        unknown = {a["category_id"] for anns in s.annotations.values() for a in anns} - set(labels.coco_to_index)
        if name != "train" and unknown:
            summary.warnings.append(f"{name}: has boxes for categories not in train (ids {sorted(unknown)}); they're ignored")
    if problems:
        raise DataError(problems)

    counts = Counter(a["category_id"] for anns in splits["train"].annotations.values() for a in anns)
    summary.classes = {labels.names[i]: counts.get(cid, 0) for cid, i in labels.coco_to_index.items()}

    # Same automatic warnings as the prototype's Data screen.
    if "test" not in splits:
        summary.warnings.append("no test split: the final score will use the validation split, which is optimistic")
    n_train = summary.splits["train"]["images"]
    if n_train < 500:
        summary.warnings.append(f"only {n_train} training images; 500+ usually gives a much better model")
    c = [v for v in summary.classes.values() if v > 0]
    if len(c) > 1 and max(c) > 3 * min(c):
        summary.warnings.append("classes are imbalanced (more than 3x difference); the rarer ones may be missed more")
    return summary
