"""Build a new dataset by merging other datasets, with their classes mapped onto one set of names.

A *recipe* names the new dataset, the classes it has, and its sources. For each source class it says what that class
becomes:

    "cigarette"  -> its boxes become this class of the new dataset
    "remove"     -> its boxes are dropped; the image stays, as a picture with nothing to find
                    (right for classes that truly aren't a detection, e.g. not_smoking, person)
    "skip"       -> images with this class are left out entirely
                    (right for things that might look like a detection, e.g. vape)

Splits are kept as the sources have them (train stays train, test stays test), so a source's test images are never
trained on; a source with only a train split (e.g. hard negatives) goes to train.

The result is an ordinary COCO JSON dataset (data/<id>/train|valid|test + _annotations.coco.json) with recipe.json
(how to build it again) and ATTRIBUTION.txt (every source and its license; CC BY needs the credit). Images are hard
links to the sources' files where the disk allows, else copies. No torch here.
"""

from __future__ import annotations

import json
import os
import re
import shutil
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from studio.core.licenses import worst
from studio.data.coco import ANNOTATION_FILES, SPLIT_FOLDERS, DataError, find_split, load_split

REMOVE, SKIP = "remove", "skip"
RECIPE_FILE = "recipe.json"
SPLITS = ("train", "valid", "test")
ID_PATTERN = r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}"


class SourceSpec(BaseModel):
    """One source: a registry dataset (`dataset`), or a folder (`path`, e.g. hard negatives) with its license."""
    model_config = ConfigDict(extra="forbid")
    dataset: str | None = None
    path: str | None = None
    name: str | None = None
    license: str | None = None
    lic: str | None = None
    # source class -> a class of the new dataset, "remove" or "skip". Classes left out get a suggestion.
    mapping: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _one_of(self) -> "SourceSpec":
        if bool(self.dataset) == bool(self.path):
            raise ValueError("give either 'dataset' (a registry id) or 'path' (a folder), not both")
        return self


class Recipe(BaseModel):
    model_config = ConfigDict(extra="forbid")
    id: str = Field(pattern=f"^{ID_PATTERN}$")
    name: str = Field(min_length=1)
    classes: list[str] = Field(min_length=1)
    sources: list[SourceSpec] = Field(min_length=1)
    split: str = "keep"                  # keep each source's train / valid / test
    alert_classes: list[str] | None = None

    @field_validator("classes")
    @classmethod
    def _classes(cls, v: list[str]) -> list[str]:
        v = [c.strip() for c in v]
        if any(not c for c in v):
            raise ValueError("class names can't be empty")
        if len(set(v)) != len(v):
            raise ValueError("a class is listed twice")
        if {REMOVE, SKIP} & set(v):
            raise ValueError(f"'{REMOVE}' and '{SKIP}' can't be class names")
        return v

    @field_validator("split")
    @classmethod
    def _split(cls, v: str) -> str:
        if v != "keep":
            raise ValueError("only split: keep is supported (each source keeps its own train / valid / test)")
        return v


@dataclass
class ResolvedSource:
    """A source with its folder and license known (registry datasets resolved by the caller)."""
    label: str                    # for messages and the attribution
    root: Path
    license: str
    lic: str
    alert_classes: list[str] | None = None
    url: str = ""
    spec: SourceSpec | None = None


# --------------------------------------------------------------------------- mapping suggestions
_NEGATIVE = re.compile(r"^(not|no|non)[-_ ]?")
_NEGATIVE_WORDS = {"person", "people", "human", "face", "background", "nothing", "none", "other"}
_SYNONYMS = {
    "cigarette": {"cig", "cigs", "cigarette", "cigarettes", "cigar", "cigars", "joint", "butt"},
    "smoking": {"smoking", "smoker", "smokers", "smoke", "personsmoking", "smokingperson", "peoplesmoking"},
}


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", name.lower())


def suggest(source_class: str, classes: list[str]) -> str:
    """A first guess for where `source_class` goes; the user checks it. Unknown classes are skipped (the safe choice:
    an image of something unknown that is kept as 'nothing to find' could teach the model the wrong thing)."""
    raw = source_class.strip().lower()
    n = _norm(source_class)
    if _NEGATIVE.match(raw) or n in _NEGATIVE_WORDS:
        return REMOVE
    for c in classes:                       # same name, ignoring case, spaces, plural
        cn = _norm(c)
        if n == cn or n.rstrip("s") == cn.rstrip("s"):
            return c
    for c in classes:                       # known synonyms of the target's name
        syn = _SYNONYMS.get(_norm(c).rstrip("s"))
        if syn and n in syn:
            return c
    for c in classes:                       # one name inside the other ("person_smoking" -> smoking)
        cn = _norm(c)
        if len(cn) >= 4 and (cn in n or n in cn):
            return c
    return SKIP


# --------------------------------------------------------------------------- preview and build
@dataclass
class Plan:
    recipe: Recipe
    sources: list[dict[str, Any]] = field(default_factory=list)   # per source: classes with boxes, mapping used, ...
    splits: dict[str, dict[str, Any]] = field(default_factory=dict)  # split -> images, boxes per class, skipped
    license: str = ""
    lic: str = "green"
    warnings: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)
    _work: list[tuple[int, str, Any, dict[int, str]]] = field(default_factory=list, repr=False)

    def to_json(self) -> dict[str, Any]:
        return {"recipe": self.recipe.model_dump(), "sources": self.sources, "splits": self.splits,
                "license": self.license, "lic": self.lic, "warnings": self.warnings, "problems": self.problems,
                "classes": self.recipe.classes}


def _source_splits(root: Path) -> dict[str, Any]:
    if not root.is_dir():
        raise DataError([f"folder not found: {root}"])
    found = {s: load_split(root, s) for s in SPLITS if find_split(root, s) is not None}
    if not found:
        raise DataError([f"{root}: no COCO JSON splits (train/, valid/, test/ with {ANNOTATION_FILES[0]})"])
    return found


def plan(recipe: Recipe, sources: list[ResolvedSource]) -> Plan:
    """What the new dataset would contain. Fills in suggested mappings for classes the recipe doesn't map."""
    p = Plan(recipe)
    classes = recipe.classes
    totals = {s: {"images": 0, "boxes": Counter(), "empty": 0, "skipped": 0} for s in SPLITS}
    lics = []
    for i, src in enumerate(sources):
        spec = src.spec or SourceSpec(path=str(src.root))
        try:
            splits = _source_splits(src.root)
        except DataError as e:
            p.problems += [f"{src.label}: {x}" for x in e.problems]
            continue
        lics.append(src.lic)
        # Classes with boxes (Roboflow's empty parent category is left out), with their box counts.
        names: dict[int, str] = {}
        counts: Counter = Counter()
        for split in splits.values():
            names.update({c["id"]: c["name"] for c in split.categories})
            counts.update(names.get(a["category_id"], "?") for anns in split.annotations.values() for a in anns)
        mapping: dict[str, str] = {}
        suggested: list[str] = []
        for cls in sorted(counts):
            target = spec.mapping.get(cls)
            if target is None:
                target = suggest(cls, classes)
                suggested.append(cls)
            elif target not in classes and target not in (REMOVE, SKIP):
                p.problems.append(f"{src.label}: '{cls}' is mapped to '{target}', which isn't a class of the new "
                                  f"dataset {classes} (or '{REMOVE}' / '{SKIP}')")
            mapping[cls] = target
        unknown = sorted(set(spec.mapping) - set(counts))
        if unknown:
            p.warnings.append(f"{src.label}: mapped classes {unknown} have no boxes in it; ignored")
        placed = {}
        for name, split in splits.items():
            dest = name if len(splits) > 1 else "train"   # a source with one split (e.g. hard negatives) trains
            t = totals[dest]
            for img in split.images:
                anns = split.annotations.get(img["id"], [])
                targets = [mapping.get(names.get(a["category_id"], "?"), SKIP) for a in anns]
                if SKIP in targets:
                    t["skipped"] += 1
                    continue
                kept = [tg for tg in targets if tg in classes]
                t["images"] += 1
                t["boxes"].update(kept)
                if not kept:
                    t["empty"] += 1
            placed[name] = dest
            p._work.append((i, dest, split, names))
        p.sources.append({
            "index": i, "label": src.label, "dataset": spec.dataset, "path": spec.path or None, "license": src.license,
            "lic": src.lic, "classes": dict(counts), "mapping": mapping, "suggested": suggested,
            "splits": {n: len(s.images) for n, s in splits.items()}, "goes_to": placed,
        })
    p.lic = worst(*lics) if lics else "grey"
    p.license = "; ".join(f"{s['label']}: {s['license']}" for s in p.sources)
    p.splits = {s: {"images": v["images"], "boxes": {c: v["boxes"].get(c, 0) for c in classes}, "empty": v["empty"],
                    "skipped": v["skipped"]} for s, v in totals.items() if v["images"] or v["skipped"]}
    _warn(p)
    return p


def _warn(p: Plan) -> None:
    train = p.splits.get("train")
    if not train or not train["images"]:
        p.problems.append("no training images: every image was skipped, or no source has a train split")
        return
    boxes = train["boxes"]
    for c, n in boxes.items():
        if n == 0:
            p.problems.append(f"no '{c}' boxes in the training images: map a source class to it, or drop it")
    if "test" not in p.splits:
        p.warnings.append("no test images: no source has a test split, so scores will use validation images")
    if "valid" not in p.splits:
        p.problems.append("no validation images: at least one source needs a valid/ split")
    if train["images"] < 500:
        p.warnings.append(f"only {train['images']} training images; 500+ usually gives a much better model")
    vals = [v for v in boxes.values() if v > 0]
    if len(vals) > 1 and max(vals) > 3 * min(vals):
        p.warnings.append("classes are imbalanced (more than 3x difference); the rarer ones may be missed more")
    if p.lic != "green":
        p.warnings.append(f"the new dataset is marked '{p.lic}' because of a source's license; models trained on it "
                          f"will ask for confirmation before export")


def build(p: Plan, sources: list[ResolvedSource], out: Path) -> dict[str, Any]:
    """Write the dataset planned by `plan` into `out`. Rebuilding replaces a folder this builder made before (it has
    recipe.json); any other existing folder is refused, so nothing of the user's is overwritten."""
    if p.problems:
        raise DataError(p.problems)
    if out.exists():
        if not (out / RECIPE_FILE).is_file():
            raise DataError([f"{out} already exists and wasn't made by the dataset builder; choose another id"])
        for s in (*SPLITS, *(f for fs in SPLIT_FOLDERS.values() for f in fs)):
            shutil.rmtree(out / s, ignore_errors=True)
    classes = p.recipe.classes
    cat_id = {c: i + 1 for i, c in enumerate(classes)}
    coco = {s: {"images": [], "annotations": [], "categories": [{"id": cat_id[c], "name": c, "supercategory": "none"}
                                                                for c in classes]} for s in SPLITS}
    used_names: dict[str, set[str]] = {s: set() for s in SPLITS}
    next_img, next_ann = 1, 1
    linked = copied = 0
    for i, dest, split, names in p._work:
        mapping = p.sources[[s["index"] for s in p.sources].index(i)]["mapping"]
        folder = out / dest
        folder.mkdir(parents=True, exist_ok=True)
        for img in split.images:
            anns = split.annotations.get(img["id"], [])
            targets = [mapping.get(names.get(a["category_id"], "?"), SKIP) for a in anns]
            if SKIP in targets:
                continue
            src_file = split.image_path(img)
            stem = re.sub(r"[^A-Za-z0-9_.-]+", "-", Path(img["file_name"]).stem)[:40].strip("-.") or "image"
            ext = Path(img["file_name"]).suffix.lower() or ".jpg"
            name, n = f"s{i + 1}-{stem}{ext}", 1      # short names: Windows' 260-character path limit
            while name in used_names[dest]:
                n += 1
                name = f"s{i + 1}-{stem}-{n}{ext}"
            used_names[dest].add(name)
            try:
                os.link(src_file, folder / name)
                linked += 1
            except OSError:
                shutil.copy2(src_file, folder / name)
                copied += 1
            coco[dest]["images"].append({"id": next_img, "file_name": name, "width": img.get("width"),
                                         "height": img.get("height")})
            for a, tg in zip(anns, targets):
                if tg in cat_id:
                    coco[dest]["annotations"].append({"id": next_ann, "image_id": next_img, "category_id": cat_id[tg],
                                                      "bbox": a["bbox"], "area": a.get("area", a["bbox"][2] * a["bbox"][3]),
                                                      "iscrowd": a.get("iscrowd", 0)})
                    next_ann += 1
            next_img += 1
    for s, data in coco.items():
        if data["images"]:
            (out / s / ANNOTATION_FILES[0]).write_text(json.dumps(data) + "\n", encoding="utf-8")
    built = {"built": datetime.now().isoformat(timespec="seconds"), "splits": p.splits, "license": p.license,
             "lic": p.lic, "sources": [{k: s[k] for k in ("label", "dataset", "path", "license", "lic", "mapping")}
                                       for s in p.sources]}
    (out / RECIPE_FILE).write_text(json.dumps({**p.recipe.model_dump(), "result": built}, indent=1) + "\n",
                                   encoding="utf-8")
    lines = [f"{p.recipe.name}: built by Training Studio on {built['built']} from these sources.",
             "Credit them when you share the data or ship a model trained on it (CC BY requires it).", ""]
    for src, s in zip(sources, p.sources):
        lines.append(f"- {s['label']}: {s['license']}" + (f" ({src.url})" if src.url else ""))
    (out / "ATTRIBUTION.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {**built, "path": out, "linked": linked, "copied": copied}


def alert_classes_for(recipe: Recipe, p: Plan, sources: list[ResolvedSource]) -> list[str] | None:
    """The recipe's alert classes, else the sources' alert classes carried through the mapping."""
    if recipe.alert_classes:
        return [c for c in recipe.alert_classes if c in recipe.classes] or None
    out: set[str] = set()
    for src, s in zip(sources, p.sources):
        for cls in src.alert_classes or []:
            tg = s["mapping"].get(cls)
            if tg in recipe.classes:
                out.add(tg)
    return [c for c in recipe.classes if c in out] or None


def split_percent(splits: dict[str, dict[str, Any]]) -> tuple[int, int, int]:
    counts = [splits.get(s, {}).get("images", 0) for s in SPLITS]
    total = sum(counts) or 1
    pct = [round(100 * c / total) for c in counts]
    pct[0] += 100 - sum(pct)        # rounding leftovers go to train, so it adds up to 100
    return pct[0], pct[1], pct[2]


# --------------------------------------------------------------------------- with the registry
def resolve_sources(recipe: Recipe, registry, home: Path) -> tuple[list[ResolvedSource], list[str]]:
    """Registry datasets and folders -> ResolvedSource. A folder with studio-dataset.json (hard negatives) gives its
    own name and license. Returns (sources, problems)."""
    out, problems = [], []
    for i, spec in enumerate(recipe.sources):
        if spec.dataset:
            d = registry.dataset(spec.dataset)
            if d is None:
                problems.append(f"sources[{i}]: no dataset '{spec.dataset}' in the registry")
                continue
            if d.format != "COCO JSON":
                problems.append(f"sources[{i}]: '{d.id}' is {d.format}; only COCO JSON datasets can be merged for now")
                continue
            if not d.path:
                problems.append(f"sources[{i}]: '{d.id}' has no files on this machine (no path)")
                continue
            root = Path(d.path) if Path(d.path).is_absolute() else home / d.path
            out.append(ResolvedSource(d.name, root, d.license, d.license_class, d.alert_classes, d.source, spec))
        else:
            root = Path(spec.path) if Path(spec.path).is_absolute() else home / spec.path
            meta = {}
            try:
                meta = json.loads((root / "studio-dataset.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                pass
            out.append(ResolvedSource(spec.name or meta.get("name") or root.name, root,
                                      spec.license or meta.get("license") or "Unknown",
                                      spec.lic or meta.get("lic") or "grey", None, "", spec))
    return out, problems


def build_and_register(recipe: Recipe, registry, registry_dir: Path, home: Path) -> tuple[dict[str, Any], Any]:
    """Plan, build into data/<id>, and add (or, for a rebuild, replace) its registry entry.
    Returns (registry entry, the updated registry). Raises DataError with every problem."""
    from studio.core.registry import Dataset, RegistryError, load_registry

    sources, problems = resolve_sources(recipe, registry, home)
    if problems:
        raise DataError(problems)
    existing = registry.dataset(recipe.id)
    out = home / "data" / recipe.id
    if existing is not None and (not existing.path or (home / existing.path).resolve() != out.resolve()
                                 or not (out / RECIPE_FILE).is_file()):
        raise DataError([f"a dataset with id '{recipe.id}' already exists and wasn't built here; choose another id"])
    p = plan(recipe, sources)
    built = build(p, sources, out)
    entry = {
        "id": recipe.id, "name": recipe.name, "task": "detection", "format": "COCO JSON",
        "size": sum(v["images"] for v in p.splits.values()),
        "classes": p.splits["train"]["boxes"], "split": list(split_percent(p.splits)),
        "license": p.license[:500] or "Unknown", "lic": p.lic,
        "source": "Built by Training Studio from: " + ", ".join(s.label for s in sources),
        "path": f"data/{recipe.id}",
    }
    alert = alert_classes_for(recipe, p, sources)
    if alert:
        entry["alert_classes"] = alert
    try:
        Dataset.model_validate(entry)
    except Exception as e:  # noqa: BLE001 - reported to the user as a problem
        raise DataError([f"the registry entry for the new dataset is invalid: {e}"]) from None
    path = registry_dir / "datasets.json"
    raw = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    raw = [d for d in raw if d.get("id") != recipe.id] + [entry]
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(raw, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    os.replace(tmp, path)
    try:
        updated = load_registry(registry_dir)
    except RegistryError as e:
        raise DataError(e.problems) from None
    return {**entry, "built": built["built"], "linked": built["linked"], "copied": built["copied"]}, updated
