import torch

from studio.eval.detection import DetectionScorer, match_counts


def t(rows):
    return torch.tensor(rows, dtype=torch.float32).reshape(-1, 4)


def test_match_counts_tp_fp_fn():
    gt = t([[0, 0, 10, 10], [20, 20, 30, 30]])
    gl = torch.tensor([0, 0])
    pred = t([[0, 0, 10, 10], [0, 0, 10, 11], [50, 50, 60, 60]])  # 1 hit, 1 duplicate, 1 miss
    pl = torch.tensor([0, 0, 0])
    assert match_counts(pred, pl, gt, gl)[0] == [1, 2, 1]


def test_wrong_class_is_not_a_match():
    gt, gl = t([[0, 0, 10, 10]]), torch.tensor([0])
    pred, pl = t([[0, 0, 10, 10]]), torch.tensor([1])
    c = match_counts(pred, pl, gt, gl)
    assert c[0] == [0, 0, 1] and c[1] == [0, 1, 0]


def test_scorer_perfect_and_empty_images():
    s = DetectionScorer(["cigarette", "smoking"])
    gt = t([[10, 10, 40, 40]])
    s.update({"boxes": gt.clone(), "scores": torch.tensor([0.9]), "labels": torch.tensor([0])}, gt, torch.tensor([0]))
    # A hard negative: nothing there, nothing predicted above the threshold.
    s.update({"boxes": t([[0, 0, 5, 5]]), "scores": torch.tensor([0.1]), "labels": torch.tensor([1])},
             t([]), torch.tensor([], dtype=torch.long))
    r = s.compute()
    assert r["metrics"]["mAP50"] == 1.0
    assert r["metrics"]["Precision"] == 1.0 and r["metrics"]["Recall"] == 1.0
    assert r["per_class"]["cigarette"]["boxes"] == 1
    assert r["per_class"]["smoking"]["Recall"] is None   # no smoking boxes at all: undefined, not 0
    assert r["images"] == 2


def test_low_confidence_counts_for_map_but_not_precision():
    s = DetectionScorer(["cigarette"], conf_threshold=0.5)
    gt = t([[10, 10, 40, 40]])
    s.update({"boxes": gt.clone(), "scores": torch.tensor([0.2]), "labels": torch.tensor([0])}, gt, torch.tensor([0]))
    r = s.compute()["metrics"]
    assert r["mAP50"] == 1.0          # ranked first, so AP is perfect
    assert r["Recall"] == 0.0         # but below 0.5 it isn't reported as a detection
    assert r["Precision"] is None     # nothing above the threshold
