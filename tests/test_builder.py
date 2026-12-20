"""Building a dataset by merging others with their classes mapped (studio/data/builder.py, its API and CLI)."""

import io
import json
import shutil
import zipfile
from pathlib import Path

import pytest

from studio.core.registry import load_registry
from studio.data.builder import REMOVE, SKIP, Recipe, ResolvedSource, build, build_and_register, plan, suggest
from studio.data.coco import DataError, load_split, summarize
from tests.conftest import make_coco_dataset
from tests.test_backend import api  # noqa: F401  (a fixture)
from tests.test_backend_media import _dataset_in_home

CLASSES = ["cigarette", "smoking"]


def rename_classes(root: Path, names: dict[str, str]) -> Path:
    """Give a synthetic dataset other class names, like a different Roboflow project would."""
    for f in root.glob("*/_annotations.coco.json"):
        data = json.loads(f.read_text())
        for c in data["categories"]:
            c["name"] = names.get(c["name"], c["name"])
        f.write_text(json.dumps(data))
    return root


def hard_negative_folder(root: Path, n=3) -> Path:
    from PIL import Image

    (root / "train").mkdir(parents=True)
    images = []
    for i in range(n):
        Image.new("RGB", (40, 30), (i * 40, 0, 0)).save(root / "train" / f"frame-{i}.jpg")
        images.append({"id": i + 1, "file_name": f"frame-{i}.jpg", "width": 40, "height": 30})
    (root / "train" / "_annotations.coco.json").write_text(json.dumps({"images": images, "annotations": [],
                                                                        "categories": []}))
    (root / "studio-dataset.json").write_text(json.dumps({"name": "False alarms", "license": "Own footage",
                                                          "lic": "grey", "sources": {}}))
    return root


@pytest.mark.parametrize("name,expected", [
    ("cigarette", "cigarette"), ("Cigarettes", "cigarette"), ("cig", "cigarette"), ("cigar", "cigarette"),
    ("smoker", "smoking"), ("person_smoking", "smoking"), ("Smoking", "smoking"),
    ("not_smoking", REMOVE), ("no-smoking", REMOVE), ("person", REMOVE),
    ("vape", SKIP), ("phone", SKIP),
])
def test_mapping_suggestions(name, expected):
    assert suggest(name, CLASSES) == expected


def _sources(tmp_path):
    a = make_coco_dataset(tmp_path / "a")
    b = rename_classes(make_coco_dataset(tmp_path / "b", seed=3), {"cigarette": "Cig", "smoking": "vape"})
    hn = hard_negative_folder(tmp_path / "hn")
    return [ResolvedSource("Set A", a, "CC BY 4.0", "green", ["cigarette", "smoking"]),
            ResolvedSource("Set B", b, "CC0", "green"),
            ResolvedSource("False alarms", hn, "Own footage", "grey")]


def test_merge_maps_classes_keeps_splits_and_writes_a_normal_dataset(tmp_path):
    sources = _sources(tmp_path)
    recipe = Recipe(id="merged", name="Merged", classes=CLASSES, sources=[{"path": str(s.root)} for s in sources])
    p = plan(recipe, sources)
    assert p.sources[1]["mapping"] == {"Cig": "cigarette", "vape": SKIP}           # suggested
    assert p.sources[2]["goes_to"] == {"train": "train"} and p.lic == "grey"
    b = load_split(sources[1].root, "train")
    names = {c["id"]: c["name"] for c in b.categories}
    with_vape = sum(1 for img in b.images if any(names[a["category_id"]] == "vape" for a in b.annotations.get(img["id"], [])))
    a_train = len(load_split(sources[0].root, "train").images)
    assert p.splits["train"]["skipped"] == with_vape
    assert p.splits["train"]["images"] == a_train + len(b.images) - with_vape + 3
    assert set(p.splits) == {"train", "valid", "test"}                              # every split kept

    out = tmp_path / "data" / "merged"
    built = build(p, sources, out)
    s = summarize(out)                                                              # a normal COCO dataset
    assert s.splits["train"]["images"] == p.splits["train"]["images"]
    assert set(s.classes) == set(CLASSES)
    assert built["linked"] + built["copied"] == sum(v["images"] for v in p.splits.values())
    saved = json.loads((out / "recipe.json").read_text())
    assert saved["classes"] == CLASSES and saved["result"]["lic"] == "grey"
    assert "Set A: CC BY 4.0" in (out / "ATTRIBUTION.txt").read_text()
    test_files = {img["file_name"] for img in load_split(out, "test").images}
    assert test_files and all(n.startswith(("s1-", "s2-")) for n in test_files)  # tests stay tests; no hard negatives


def test_explicit_mapping_wins_and_bad_targets_are_problems(tmp_path):
    sources = _sources(tmp_path)[:2]
    specs = [{"path": str(sources[0].root), "mapping": {"smoking": REMOVE}}, {"path": str(sources[1].root),
             "mapping": {"Cig": "cigarette", "vape": "smokin"}}]
    p = plan(Recipe(id="m", name="m", classes=CLASSES, sources=specs), [
        ResolvedSource(s.label, s.root, s.license, s.lic, spec=type("S", (), {"mapping": sp["mapping"], "dataset": None,
                                                                             "path": sp["path"]})())
        for s, sp in zip(sources, specs)])
    assert any("'smokin'" in x for x in p.problems)
    assert any("no 'smoking' boxes" in x for x in p.problems)                     # smoking removed everywhere
    with pytest.raises(DataError):
        build(p, sources, tmp_path / "data" / "m")


def test_recipe_checks():
    with pytest.raises(ValueError):
        Recipe(id="bad id", name="x", classes=CLASSES, sources=[{"dataset": "a"}])
    with pytest.raises(ValueError):
        Recipe(id="x", name="x", classes=["skip"], sources=[{"dataset": "a"}])
    with pytest.raises(ValueError):
        Recipe(id="x", name="x", classes=CLASSES, sources=[{"dataset": "a", "path": "b"}])
    with pytest.raises(ValueError):
        Recipe(id="x", name="x", classes=CLASSES, sources=[{"dataset": "a"}], split="random")


def test_build_registers_rebuilds_in_place_and_never_overwrites_other_folders(tmp_path):
    from studio.core.registry import default_registry_dir

    home, reg_dir = tmp_path / "home", tmp_path / "registry"
    shutil.copytree(default_registry_dir(), reg_dir)
    make_coco_dataset(home / "data" / "smoking")
    hard_negative_folder(home / "data" / "hard-negatives" / "smoking")
    recipe = Recipe(id="smoking-v2", name="Smoking v2", classes=CLASSES,
                    sources=[{"dataset": "smoking"}, {"path": "data/hard-negatives/smoking"}])
    entry, reg = build_and_register(recipe, load_registry(reg_dir), reg_dir, home)
    d = reg.dataset("smoking-v2")
    assert d.path == "data/smoking-v2" and d.license_class == "grey" and d.alert_classes == ["cigarette", "smoking"]
    assert sum(d.split) == 100 and entry["size"] == d.size
    # Rebuild with only the first source: the entry is replaced, not added twice, and old files are gone.
    smaller = recipe.model_copy(update={"sources": recipe.sources[:1]})
    entry2, reg2 = build_and_register(smaller, reg, reg_dir, home)
    assert [x.id for x in reg2.datasets].count("smoking-v2") == 1 and entry2["size"] == entry["size"] - 3
    assert not list((home / "data" / "smoking-v2" / "train").glob("s2-*"))
    assert reg2.dataset("smoking-v2").license_class == "green"
    # An id that belongs to a dataset not built here is refused; a folder not made by the builder isn't touched.
    with pytest.raises(DataError, match="already exists"):
        build_and_register(recipe.model_copy(update={"id": "smoking"}), reg2, reg_dir, home)
    (home / "data" / "mine").mkdir()
    (home / "data" / "mine" / "keep.txt").write_text("mine")
    from studio.data.builder import resolve_sources

    mine = recipe.model_copy(update={"id": "mine"})
    srcs, _ = resolve_sources(mine, reg2, home)
    with pytest.raises(DataError, match="wasn't made by the dataset builder"):
        build(plan(mine, srcs), srcs, home / "data" / "mine")
    assert (home / "data" / "mine" / "keep.txt").read_text() == "mine"


def test_merge_api_preview_build_recipe_and_zip(api, coco_dataset):  # noqa: F811
    _dataset_in_home(api, coco_dataset)
    other = rename_classes(make_coco_dataset(api.backend.home / "data" / "other", seed=5), {"cigarette": "cig"})
    api.post("/api/registry/dataset", json={"id": "other", "name": "Other", "task": "detection", "format": "COCO JSON",
                                            "size": 12, "split": [50, 25, 25], "license": "CC0", "lic": "green",
                                            "path": "data/other"})
    recipe = {"id": "both", "name": "Both", "classes": CLASSES, "split": "keep",
              "sources": [{"dataset": "smoking", "mapping": {}}, {"dataset": "other", "mapping": {}}]}
    p = api.post("/api/datasets/merge/preview", json={"recipe": recipe}).json()
    assert p["sources"][1]["mapping"] == {"cig": "cigarette", "smoking": "smoking"} and not p["problems"]
    assert p["rebuild"] is False
    bad = api.post("/api/datasets/merge/preview", json={"recipe": {**recipe, "id": "no spaces"}})
    assert bad.status_code == 422
    built = api.post("/api/datasets/merge", json={"recipe": recipe})
    assert built.status_code == 201 and built.json()["id"] == "both"
    assert any(d["id"] == "both" and d["available"] for d in api.get("/api/datasets").json())
    assert api.get("/api/datasets/both/check").json()["splits"]["train"]["images"] == 12
    assert api.get("/api/datasets/both/recipe").json()["sources"][1]["dataset"] == "other"
    assert api.get("/api/datasets/smoking/recipe").status_code == 404                  # not a merged dataset
    assert api.post("/api/datasets/merge/preview", json={"recipe": recipe}).json()["rebuild"] is True
    z = api.get("/api/datasets/both/download")
    assert z.status_code == 200
    names = zipfile.ZipFile(io.BytesIO(z.content)).namelist()
    assert "both/train/_annotations.coco.json" in names and "both/recipe.json" in names
    assert api.get("/api/datasets/nope/download").status_code == 404


def test_cli_dry_run_and_build(tmp_path, capsys):
    from studio.cli import main
    from studio.core.registry import default_registry_dir

    home = tmp_path / "home"
    shutil.copytree(default_registry_dir(), home / "registry")
    make_coco_dataset(home / "data" / "smoking")
    recipe = tmp_path / "recipe.json"
    recipe.write_text(json.dumps({"id": "v2", "name": "V2", "classes": CLASSES, "sources": [{"dataset": "smoking"}]}))
    assert main(["data", "build", str(recipe), "--home", str(home), "--dry-run"]) == 0
    assert "Dry run" in capsys.readouterr().out and not (home / "data" / "v2").exists()
    assert main(["data", "build", str(recipe), "--home", str(home)]) == 0
    assert (home / "data" / "v2" / "recipe.json").is_file()
    assert load_registry(home / "registry").dataset("v2") is not None
