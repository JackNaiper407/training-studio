import json

import pytest

from conftest import make_coco_dataset
from studio.data.coco import DataError, build_label_map, find_split, load_split, summarize, take_subset


def test_summary_of_a_roboflow_style_export(coco_dataset):
    s = summarize(coco_dataset)
    assert set(s.splits) == {"train", "valid", "test"}
    assert s.splits["train"]["images"] == 6
    assert s.splits["train"]["empty"] == 1                  # the hard-negative image
    assert list(s.classes) == ["cigarette", "smoking"]      # parent category dropped
    assert s.dropped_categories == ["smoking-parent (id 0)"]
    assert any("500+" in w for w in s.warnings)             # tiny dataset warning


def test_label_map_only_has_categories_with_boxes(coco_dataset):
    labels = build_label_map(load_split(coco_dataset, "train"))
    assert labels.names == ["cigarette", "smoking"]
    assert labels.coco_to_index == {1: 0, 2: 1}
    assert labels.id2label == {0: "cigarette", 1: "smoking"}


def test_val_folder_name_is_accepted(tmp_path):
    root = make_coco_dataset(tmp_path, counts={"train": 3, "val": 2})
    assert find_split(root, "valid").parent.name == "val"
    s = summarize(root)
    assert "test" not in s.splits
    assert any("no test split" in w for w in s.warnings)


def test_missing_folder_and_splits(tmp_path):
    with pytest.raises(DataError, match="not found"):
        summarize(tmp_path / "nope")
    (tmp_path / "empty").mkdir()
    with pytest.raises(DataError) as e:
        summarize(tmp_path / "empty")
    assert len(e.value.problems) == 2  # no train, no valid


def test_missing_image_files_are_reported(coco_dataset):
    (coco_dataset / "train" / "img_000.jpg").unlink()
    with pytest.raises(DataError, match="1 image file"):
        summarize(coco_dataset)


def test_bad_json_is_reported(coco_dataset):
    (coco_dataset / "valid" / "_annotations.coco.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(DataError, match="JSON"):
        summarize(coco_dataset)


def test_train_without_boxes_is_rejected(tmp_path):
    root = make_coco_dataset(tmp_path, counts={"train": 1, "valid": 1})  # single image = the empty one
    with pytest.raises(DataError, match="no labelled boxes"):
        summarize(root)


def test_imbalance_warning(coco_dataset):
    f = coco_dataset / "train" / "_annotations.coco.json"
    data = json.loads(f.read_text(encoding="utf-8"))
    extra = [dict(a, id=1000 + i, category_id=1) for i, a in enumerate(data["annotations"] * 4)]
    data["annotations"] = [a for a in data["annotations"] if a["category_id"] == 2][:1] + extra
    f.write_text(json.dumps(data), encoding="utf-8")
    assert any("imbalanced" in w for w in summarize(coco_dataset).warnings)


def test_subset_count_fraction_and_seed(tmp_path):
    root = make_coco_dataset(tmp_path, counts={"train": 20, "valid": 2})
    train = load_split(root, "train")
    a = take_subset(train, 5, seed=1)
    assert len(a.images) == 5
    assert set(a.annotations) <= {img["id"] for img in a.images}   # boxes follow their images
    assert [i["id"] for i in take_subset(train, 5, seed=1).images] == [i["id"] for i in a.images]  # repeatable
    assert [i["id"] for i in take_subset(train, 5, seed=2).images] != [i["id"] for i in a.images]
    assert len(take_subset(train, 0.25, seed=1).images) == 5
    assert take_subset(train, None, seed=1) is train
    assert take_subset(train, 100, seed=1) is train                 # more than there is: use all
