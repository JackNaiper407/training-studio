"""Image classification with Hugging Face Transformers: ViT, DINOv2, ConvNeXt, ... and timm models through
transformers' timm wrapper (any AutoModelForImageClassification). Data: one folder per class (studio.data.folders).

Preprocessing is the same simple recipe everywhere, so training, prediction and the ONNX bundle can't disagree:
resize to imgsz x imgsz (bilinear), scale to 0-1, normalize with the model's mean/std. It is saved with the model
as studio-preprocess.json. Training adds augmentation on top (random crop, flip, colour).
"""

from __future__ import annotations

import inspect
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from studio.data.folders import FolderSplit, load_split, take_subset
from studio.inference.base import Classifier, Guess
from studio.plugins.frameworks.base import RunContext, TrainResult
from studio.plugins.frameworks.hf.common import fit

PREPROCESS_FILE = "studio-preprocess.json"
IMAGENET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])


# --------------------------------------------------------------------------- preprocessing
def mean_std(processor) -> tuple[list[float], list[float]]:
    """The model's normalization: from its image processor (timm models keep it in data_config)."""
    mean, std = getattr(processor, "image_mean", None), getattr(processor, "image_std", None)
    cfg = getattr(processor, "data_config", None) or {}
    mean, std = mean or cfg.get("mean"), std or cfg.get("std")
    if not mean or not std:
        return IMAGENET
    return [float(v) for v in mean], [float(v) for v in std]


def transforms(size: int, mean: list[float], std: list[float], aug: str | None = None):
    """Eval: resize + normalize. Train (`aug` = light / standard / heavy): random crop, flip and colour first."""
    from torchvision.transforms import v2 as T

    tail = [T.ToImage(), T.ToDtype(torch.float32, scale=True), T.Normalize(mean, std)]
    if not aug or aug == "none":
        return T.Compose([T.Resize((size, size), antialias=True), *tail])
    scale = {"light": (0.8, 1.0), "standard": (0.6, 1.0), "heavy": (0.4, 1.0)}.get(aug, (0.6, 1.0))
    steps = [T.RandomResizedCrop((size, size), scale=scale, antialias=True), T.RandomHorizontalFlip()]
    if aug != "light":
        steps.append(T.ColorJitter(0.3, 0.3, 0.3, 0.05))
    if aug == "heavy":
        steps += [T.RandomApply([T.GaussianBlur(5, (0.1, 2.0))], p=0.3), T.RandomGrayscale(p=0.1)]
    return T.Compose([*steps, *tail])


def _fix_saved_labels(model_dir: Path, names: list[str]) -> None:
    """transformers' timm wrapper (5.x) saves the pretrained checkpoint's label names (e.g. 1000 ImageNet classes)
    instead of ours; write ours, so any tool that reads config.json sees the right classes."""
    path = Path(model_dir) / "config.json"
    cfg = json.loads(path.read_text(encoding="utf-8"))
    if "label_names" in cfg and cfg["label_names"] != names:
        cfg["label_names"] = names
        path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")


def model_labels(model_dir: Path) -> list[str]:
    """The class names, in output order, of a trained classifier."""
    pre = Path(model_dir) / PREPROCESS_FILE
    if pre.is_file():
        labels = json.loads(pre.read_text(encoding="utf-8")).get("labels")
        if labels:
            return list(labels)
    cfg = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    if cfg.get("label_names"):
        return list(cfg["label_names"])
    return [cfg["id2label"][str(i)] for i in range(len(cfg["id2label"]))]


def load_preprocess(model_dir: Path) -> dict[str, Any]:
    return json.loads((Path(model_dir) / PREPROCESS_FILE).read_text(encoding="utf-8"))


def _needs_interpolation(model, size: int) -> bool:
    """ViT-style models learned position embeddings for one image size; other sizes need interpolation."""
    native = getattr(model.config, "image_size", None)
    native = native[0] if isinstance(native, (list, tuple)) else native
    return bool(native and native != size and "interpolate_pos_encoding" in inspect.signature(model.forward).parameters)


# --------------------------------------------------------------------------- dataset
class FolderDataset(torch.utils.data.Dataset):
    def __init__(self, split: FolderSplit, label2id: dict[str, int], transform):
        self.items = [(rel, label2id[c]) for rel, c in split.items if c in label2id]  # unknown classes are skipped
        self.split, self.transform = split, transform

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> dict[str, Any]:
        rel, label = self.items[i]
        image = Image.open(self.split.image_path(rel)).convert("RGB")
        return {"pixel_values": self.transform(image), "labels": label}


def make_collate(interpolate: bool):
    def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
        out = {"pixel_values": torch.stack([b["pixel_values"] for b in batch]),
               "labels": torch.tensor([b["labels"] for b in batch], dtype=torch.long)}
        if interpolate:
            out["interpolate_pos_encoding"] = True
        return out

    return collate


def _freeze_backbone(model, ctx: RunContext) -> None:
    """Train only the classification head."""
    timm_model = getattr(model, "timm_model", None)
    if timm_model is not None and hasattr(timm_model, "get_classifier"):
        head = {id(p) for p in timm_model.get_classifier().parameters()}
        params = [p for p in model.parameters() if id(p) not in head]
    else:
        base = getattr(model, getattr(model, "base_model_prefix", ""), None)
        params = list(base.parameters()) if base is not None and base is not model else []
    for p in params:
        p.requires_grad = False
    ctx.log(f"Backbone frozen ({sum(p.numel() for p in params) / 1e6:.1f}M parameters won't change)."
            if params else "! Couldn't find this model's backbone to freeze; training all of it.")


# --------------------------------------------------------------------------- training
def train(ctx: RunContext) -> TrainResult:
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    s = ctx.settings
    train_split = load_split(ctx.data_root, "train")
    valid_split = load_split(ctx.data_root, "valid")
    names = train_split.classes  # from the full split, so a subset can't lose a rare class
    label2id = {n: i for i, n in enumerate(names)}
    total = len(train_split.items)
    train_split = take_subset(train_split, ctx.run.config.subset, ctx.run.config.seed)
    used = len(train_split.items)
    ctx.log(f"Classes: {names}  |  train {used}" + (f" of {total} (subset)" if used < total else "")
            + f" images, valid {len(valid_split.items)}")

    ref = ctx.run.model.ref
    processor = AutoImageProcessor.from_pretrained(ref)
    model = AutoModelForImageClassification.from_pretrained(
        ref, num_labels=len(names), id2label=dict(enumerate(names)), label2id=label2id,
        ignore_mismatched_sizes=True,  # replaces the pretrained head (e.g. ImageNet's 1000 classes) with ours
    )
    if s.get("freeze"):
        _freeze_backbone(model, ctx)
    size = int(s["imgsz"])
    mean, std = mean_std(processor)
    interpolate = _needs_interpolation(model, size)
    train_ds = FolderDataset(train_split, label2id, transforms(size, mean, std, s.get("aug", "standard")))
    valid_ds = FolderDataset(valid_split, label2id, transforms(size, mean, std))

    def save_extra(model_dir: Path) -> None:
        processor.save_pretrained(model_dir)
        (model_dir / PREPROCESS_FILE).write_text(json.dumps({
            "labels": names, "image_size": [size, size], "rescale_factor": 1 / 255,
            "normalize": {"mean": mean, "std": std}, "interpolate_pos_encoding": interpolate}, indent=2) + "\n",
            encoding="utf-8")
        _fix_saved_labels(model_dir, names)

    smoothing = float(s.get("smoothing", 0) or 0)
    model_dir, info = fit(ctx, model, train_ds, valid_ds, make_collate(interpolate),
                          reload=AutoModelForImageClassification.from_pretrained, save_extra=save_extra,
                          max_grad_norm=1.0, **({"label_smoothing_factor": smoothing} if smoothing else {}))
    return TrainResult(model_dir, names, {"train_images": used, "train_images_total": total, **info})


# --------------------------------------------------------------------------- prediction
class HFClassifier(Classifier):
    """A trained run's classifier, run with PyTorch on cuda / mps / cpu."""

    def __init__(self, model_dir: Path, device: str):
        from transformers import AutoModelForImageClassification

        self.device = device
        self.model = AutoModelForImageClassification.from_pretrained(model_dir).to(device).eval()
        self.labels = model_labels(model_dir)
        pre = load_preprocess(model_dir)
        self.interpolate = bool(pre.get("interpolate_pos_encoding"))
        self.transform = transforms(pre["image_size"][0], pre["normalize"]["mean"], pre["normalize"]["std"])
        self.source = f"{model_dir} (PyTorch, {device})"

    @torch.no_grad()
    def probabilities(self, images: list[np.ndarray]) -> np.ndarray:
        x = torch.stack([self.transform(Image.fromarray(im)) for im in images]).to(self.device)
        kw = {"interpolate_pos_encoding": True} if self.interpolate else {}
        return torch.softmax(self.model(pixel_values=x, **kw).logits.float(), -1).cpu().numpy()

    def classify(self, images: list[np.ndarray], top_k: int = 5) -> list[list[Guess]]:
        if not images:
            return []
        return [top_guesses(p, self.labels, top_k) for p in self.probabilities(images)]


def top_guesses(probs: np.ndarray, labels: list[str], k: int) -> list[Guess]:
    order = np.argsort(-probs)[:k]
    return [Guess(labels[i], float(probs[i])) for i in order]


# --------------------------------------------------------------------------- evaluation
def scores(truth: list[int], pred: list[int], labels: list[str]) -> dict[str, Any]:
    """Accuracy, macro F1 / precision / recall, per-class numbers and the confusion matrix."""
    n = len(labels)
    m = np.zeros((n, n), dtype=int)
    for t, p in zip(truth, pred):
        m[t, p] += 1
    per_class, f1s, ps, rs = {}, [], [], []
    for i, name in enumerate(labels):
        tp, support, said = int(m[i, i]), int(m[i].sum()), int(m[:, i].sum())
        p = tp / said if said else None
        r = tp / support if support else None
        f1 = 2 * p * r / (p + r) if p and r else (0.0 if support else None)
        per_class[name] = {"Precision": _r(p), "Recall": _r(r), "F1": _r(f1), "images": support}
        if support:  # macro averages over the classes that appear in this split
            f1s.append(f1 or 0.0)
            ps.append(p or 0.0)
            rs.append(r or 0.0)
    total = int(m.sum())
    return {
        "metrics": {
            "Accuracy": _r(np.trace(m) / total if total else None),
            "F1 (macro)": _r(float(np.mean(f1s)) if f1s else None),
            "Precision": _r(float(np.mean(ps)) if ps else None),
            "Recall": _r(float(np.mean(rs)) if rs else None),
        },
        "per_class": per_class,
        "images": total,
        "matrix": m.tolist(),
    }


def _r(v):
    return None if v is None else round(float(v), 4)


def evaluate(ctx: RunContext, model_dir: Path, split: str) -> dict[str, Any]:
    """Score on `split`, and write analysis.json (confusion matrix + every image's guess) for the Evaluate screen."""
    clf = HFClassifier(model_dir, ctx.device)
    result, analysis = analyze_classifier(clf, ctx.data_root, split, int(ctx.settings.get("batch", 8)), ctx.log)
    (ctx.run_dir / "analysis.json").write_text(json.dumps(analysis, indent=1) + "\n", encoding="utf-8")
    return result


def analyze_classifier(clf: Classifier, data_root: Path, split: str, batch: int = 8, log=print
                       ) -> tuple[dict[str, Any], dict[str, Any]]:
    """(scores for eval.json, analysis.json) for any Classifier, PyTorch or ONNX, on a folder-per-class split."""
    data = load_split(data_root, split)
    label2id = {n: i for i, n in enumerate(clf.labels)}
    items = [(rel, c) for rel, c in data.items if c in label2id]
    skipped = len(data.items) - len(items)
    batch = max(1, batch)
    truth, pred, rows = [], [], []
    step = max(1, len(items) // 20)
    for start in range(0, len(items), batch):
        chunk = items[start:start + batch]
        images = [np.array(Image.open(data.image_path(rel)).convert("RGB")) for rel, _ in chunk]
        for (rel, c), guesses in zip(chunk, clf.classify(images, top_k=len(clf.labels))):
            scores_by = {g.label: g.score for g in guesses}
            best = guesses[0]
            truth.append(label2id[c])
            pred.append(label2id[best.label])
            rows.append({"file": rel, "truth": c, "predicted": best.label, "score": round(best.score, 4),
                         "truth_score": round(scores_by.get(c, 0.0), 4), "correct": best.label == c,
                         "top": [g.to_json() for g in guesses[:3]]})
        done = min(start + batch, len(items))
        if done // step != (done - len(chunk)) // step or done == len(items):
            log(f"Checked {done} of {len(items)} images ({100 * done // max(1, len(items))}%)")
    result = scores(truth, pred, clf.labels)
    result["split"] = split
    if skipped:
        result["note"] = f"{skipped} {split} images of classes the model doesn't know were left out."

    # Wrong answers first, the most confident mistakes at the top; then right answers, least sure first.
    rows.sort(key=lambda r: (r["correct"], -r["score"] if not r["correct"] else r["truth_score"]))
    analysis = {
        "format_version": 1, "task": "classification", "split": split, "labels": clf.labels,
        "matrix": {"rows": clf.labels, "cols": clf.labels, "counts": result.pop("matrix")},
        "totals": {"images": len(rows), "wrong": sum(1 for r in rows if not r["correct"])},
        "model": clf.source, "created": datetime.now().isoformat(timespec="seconds"), "images": rows,
    }
    return result, analysis


# --------------------------------------------------------------------------- export
ONNX_OPSET = 17


@torch.no_grad()
def export_onnx(model_dir: Path, out_dir: Path, log=print) -> dict[str, Any]:
    """model.onnx (pixel_values -> logits) plus the preprocessing, checked against PyTorch."""
    import warnings

    import onnxruntime as ort
    from transformers import AutoModelForImageClassification

    pre = load_preprocess(model_dir)
    model = AutoModelForImageClassification.from_pretrained(model_dir).eval()
    interpolate = bool(pre.get("interpolate_pos_encoding"))

    class Logits(torch.nn.Module):
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, pixel_values):
            kw = {"interpolate_pos_encoding": True} if interpolate else {}
            return self.m(pixel_values=pixel_values, **kw).logits

    wrapped = Logits(model).eval()
    h, w = pre["image_size"]
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "model.onnx"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            torch.onnx.export(wrapped, (torch.rand(1, 3, h, w),), str(path), input_names=["pixel_values"],
                              output_names=["logits"], opset_version=ONNX_OPSET, dynamo=False,
                              dynamic_axes={"pixel_values": {0: "batch"}, "logits": {0: "batch"}})
            exporter = "torchscript"
        except Exception as first:
            log(f"TorchScript ONNX exporter failed ({type(first).__name__}); trying the dynamo exporter ...")
            torch.onnx.export(wrapped, (torch.rand(1, 3, h, w),), str(path), input_names=["pixel_values"],
                              output_names=["logits"], dynamo=True,
                              dynamic_shapes=({0: torch.export.Dim("batch", min=1, max=64)},))
            exporter = "dynamo"
    check = torch.rand(2, 3, h, w)
    ref = wrapped(check).numpy()
    got = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]).run(["logits"], {"pixel_values": check.numpy()})[0]
    diff = float(np.abs(got - ref).max())
    if diff > 1e-3:
        raise RuntimeError(f"The ONNX model's outputs differ from PyTorch's (by {diff:.2e}); not using it.")
    return {
        "image_size": [h, w],
        "rescale_factor": pre["rescale_factor"],
        "normalize": pre["normalize"],
        "postprocess": "softmax over logits",
        "opset": ONNX_OPSET if exporter == "torchscript" else None,
        "exporter": exporter,
        "max_difference_vs_pytorch": diff,
        "check": "exact",
    }
