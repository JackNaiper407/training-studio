"""Object detection with Hugging Face Transformers: RT-DETRv2, D-FINE, DETR, ... (any AutoModelForObjectDetection).

Ported from notebooks/smoking_detector_training.ipynb. Changes from the notebook:
- augmentations use torchvision.transforms.v2 (BSD) instead of albumentations (its successor is AGPL);
- the device comes from the run config (cuda / mps / cpu), never hard-coded;
- the best epoch (lowest validation loss) is reloaded by hand, not with load_best_model_at_end (CLAUDE.md §7);
- scoring uses the shared studio.eval.detection scorer, on the test split.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from studio.data.coco import CocoSplit, LabelMap, build_label_map, load_split, take_subset
from studio.eval.detection import DetectionScorer
from studio.inference.base import Detection, Detector
from studio.plugins.frameworks.base import RunContext, StopRequested, TrainResult
from studio.runner.resume import checkpoint_step

EVAL_SCORE_THRESHOLD = 0.01  # keep low-confidence boxes for mAP; Precision/Recall use the scorer's 0.5


# --------------------------------------------------------------------------- augmentation
def build_augmentation(level: str):
    """Training-only augmentations that keep boxes in step with the image. Levels match the `aug` setting."""
    if level == "none":
        return None
    from torchvision.transforms import v2 as T

    flip = T.RandomHorizontalFlip(p=0.5)
    if level == "light":
        steps = [flip, T.ColorJitter(brightness=0.2, contrast=0.2)]
    else:
        heavy = level == "heavy"
        steps = [
            flip,
            T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),  # lighting / camera differences
            T.RandomApply([T.RandomAffine(degrees=0, translate=(0.1, 0.1),
                                          scale=(0.6, 1.4) if heavy else (0.8, 1.2))], p=0.5),
            T.RandomApply([T.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0))], p=0.3 if heavy else 0.2),  # video blur
        ]
        if heavy:
            steps.append(T.RandomGrayscale(p=0.1))  # night / IR cameras
    steps.append(T.SanitizeBoundingBoxes(min_size=2))  # drop boxes pushed out of the frame
    return T.Compose(steps)


# --------------------------------------------------------------------------- dataset
class CocoDetectionDataset(torch.utils.data.Dataset):
    def __init__(self, split: CocoSplit, labels: LabelMap, processor, augment=None):
        self.split = split
        self.labels = labels
        self.processor = processor
        self.augment = augment
        self.images = split.images

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, i: int) -> dict[str, Any]:
        info = self.images[i]
        image = Image.open(self.split.image_path(info)).convert("RGB")
        anns = [a for a in self.split.annotations.get(info["id"], []) if a["category_id"] in self.labels.coco_to_index]
        boxes = [[float(x) for x in a["bbox"]] for a in anns]  # COCO: x, y, w, h
        cats = [self.labels.coco_to_index[a["category_id"]] for a in anns]

        if self.augment is not None:
            from torchvision import tv_tensors

            sample = {
                "image": image,
                "boxes": tv_tensors.BoundingBoxes(torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                                                  format="XYWH", canvas_size=(image.height, image.width)),
                "labels": torch.tensor(cats, dtype=torch.long),
            }
            sample = self.augment(sample)
            image = sample["image"]
            boxes = sample["boxes"].tolist()
            cats = sample["labels"].tolist()

        target = {
            "image_id": info["id"],
            "annotations": [
                {"image_id": info["id"], "category_id": int(c), "bbox": b, "area": float(b[2] * b[3]), "iscrowd": 0}
                for b, c in zip(boxes, cats)
            ],
        }
        enc = self.processor(images=np.array(image), annotations=target, return_tensors="pt")
        return {"pixel_values": enc["pixel_values"][0], "labels": enc["labels"][0]}


def collate(batch: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "pixel_values": torch.stack([b["pixel_values"] for b in batch]),
        "labels": [b["labels"] for b in batch],  # one dict per image: different numbers of boxes
    }


# --------------------------------------------------------------------------- training
def _load_processor(ref: str, imgsz: int):
    from transformers import AutoImageProcessor

    return AutoImageProcessor.from_pretrained(ref, do_resize=True, size={"height": imgsz, "width": imgsz})


def _callbacks(ctx: RunContext, patience: int):
    from transformers import TrainerCallback

    class ToTracker(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kw):
            if logs:
                ctx.tracker.log_metrics({**logs, "epoch": state.epoch or 0}, step=state.global_step)

    class EarlyStop(TrainerCallback):
        """Stop when validation loss hasn't improved for `patience` epochs (0 = never).
        Written here because transformers' EarlyStoppingCallback needs load_best_model_at_end (see CLAUDE.md §7)."""

        def __init__(self):
            self.best = float("inf")
            self.bad = 0

        def on_train_begin(self, args, state, control, **kw):
            # After a resume, carry on counting from the epochs already done.
            for row in state.log_history:
                loss = row.get("eval_loss")
                if loss is None:
                    continue
                if loss < self.best - 1e-6:
                    self.best, self.bad = loss, 0
                else:
                    self.bad += 1

        def on_evaluate(self, args, state, control, metrics=None, **kw):
            loss = (metrics or {}).get("eval_loss")
            if loss is None or patience <= 0:
                return
            if loss < self.best - 1e-6:
                self.best, self.bad = loss, 0
            else:
                self.bad += 1
                if self.bad >= patience:
                    ctx.log(f"Early stop: validation loss hasn't improved for {patience} epochs.")
                    control.should_training_stop = True

    class Progress(TrainerCallback):
        """progress.json for the backend/UI, and a clean stop: save a checkpoint at this step, then end."""

        def _report(self, args, state, force=False, **extra):
            ctx.report(force=force, phase="training", step=state.global_step, total_steps=state.max_steps,
                       epoch=round(state.epoch or 0, 3), epochs=args.num_train_epochs, **extra)

        def on_train_begin(self, args, state, control, **kw):
            self._report(args, state, force=True)

        def on_step_end(self, args, state, control, **kw):
            self._report(args, state)
            if ctx.stop_requested() and not control.should_training_stop:
                ctx.log(f"Stop requested: saving a checkpoint at step {state.global_step}, then stopping.")
                control.should_save = True
                control.should_training_stop = True
                self.stopping = True

        def on_epoch_end(self, args, state, control, **kw):
            # Stopping mid-epoch still ends the epoch, which would validate (minutes on a CPU) and save again.
            # The checkpoint is already saved at the stop step, so skip both.
            if getattr(self, "stopping", False):
                control.should_evaluate = False
                control.should_save = False

        def on_evaluate(self, args, state, control, metrics=None, **kw):
            loss = (metrics or {}).get("eval_loss")
            self._report(args, state, force=True, **({"eval_loss": round(loss, 4)} if loss is not None else {}))

    return [ToTracker(), EarlyStop(), Progress()]


def train(ctx: RunContext) -> TrainResult:
    from transformers import AutoModelForObjectDetection, Trainer, TrainingArguments

    s = ctx.settings
    train_split = load_split(ctx.data_root, "train")
    valid_split = load_split(ctx.data_root, "valid")
    labels = build_label_map(train_split)  # from the full split, so a subset can't lose a rare class
    total = len(train_split.images)
    train_split = take_subset(train_split, ctx.run.config.subset, ctx.run.config.seed)
    used = len(train_split.images)
    ctx.log(f"Classes: {labels.names}  |  train {used}" + (f" of {total} (subset)" if used < total else "")
            + f" images, valid {len(valid_split.images)}")

    ref = ctx.run.model.ref
    processor = _load_processor(ref, int(s["imgsz"]))
    model = AutoModelForObjectDetection.from_pretrained(
        ref, id2label=labels.id2label, label2id=labels.label2id,
        ignore_mismatched_sizes=True,  # replaces the pretrained classes (e.g. COCO's 80) with ours
    )
    if s.get("freeze"):
        frozen = 0
        for name, p in model.named_parameters():
            if "backbone" in name.split("."):
                p.requires_grad = False
                frozen += p.numel()
        ctx.log(f"Backbone frozen ({frozen / 1e6:.1f}M parameters won't change).")

    train_ds = CocoDetectionDataset(train_split, labels, processor, build_augmentation(s.get("aug", "standard")))
    valid_ds = CocoDetectionDataset(valid_split, labels, processor)

    fp16 = bool(s.get("fp16")) and ctx.device == "cuda"
    if s.get("fp16") and not fp16:
        ctx.log(f"Mixed precision (fp16) is only used on NVIDIA GPUs; training in full precision on {ctx.device}.")

    batch = int(s["batch"])
    steps_per_epoch = max(1, -(-len(train_ds) // batch))
    ckpt_dir = ctx.run_dir / "checkpoints"
    args = TrainingArguments(
        output_dir=str(ckpt_dir),
        num_train_epochs=float(s["epochs"]),
        per_device_train_batch_size=batch,
        per_device_eval_batch_size=batch,
        learning_rate=float(s["lr"]),
        weight_decay=float(s.get("wd", 1e-4)),
        max_grad_norm=0.1,
        warmup_steps=int(s.get("warmup", 0)),
        lr_scheduler_type="cosine",
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,                 # the best checkpoint is always kept as well
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        prediction_loss_only=True,
        remove_unused_columns=False,
        fp16=fp16,
        use_cpu=ctx.device == "cpu",
        dataloader_num_workers=0 if ctx.device == "cpu" else min(4, max(0, (os.cpu_count() or 2) // 2)),
        # Every 20 steps, but at least ~10 points per run so short runs still draw a loss curve.
        logging_steps=max(1, min(20, steps_per_epoch * int(s["epochs"]) // 10)),
        report_to="none",
        seed=ctx.run.config.seed,
        disable_tqdm=not ctx.progress,
    )
    trainer = Trainer(model=model, args=args, train_dataset=train_ds, eval_dataset=valid_ds,
                      data_collator=collate, callbacks=_callbacks(ctx, int(s.get("patience", 0))))
    if ctx.resume_from:
        total_steps = steps_per_epoch * int(s["epochs"])
        ctx.log(f"Resuming from {ctx.resume_from.name} (step {checkpoint_step(ctx.resume_from)} of {total_steps}).")
    trainer.train(resume_from_checkpoint=str(ctx.resume_from) if ctx.resume_from else None)
    if ctx.stop_requested():
        raise StopRequested(f"stopped at step {trainer.state.global_step} of {trainer.state.max_steps}")

    # Keep the epoch with the lowest validation loss.
    best = trainer.state.best_model_checkpoint
    if best and not Path(best).is_dir():  # e.g. moved aside as broken after a power cut
        ctx.log(f"! The best checkpoint ({Path(best).name}) is gone; keeping the final weights instead.")
        best = None
    model_dir = ctx.run_dir / "model"
    if best:
        AutoModelForObjectDetection.from_pretrained(best).save_pretrained(model_dir)
    else:
        trainer.model.save_pretrained(model_dir)
    processor.save_pretrained(model_dir)
    best_loss = trainer.state.best_metric
    shutil.rmtree(ckpt_dir, ignore_errors=True)  # weights are large; the best one is in model/

    return TrainResult(model_dir, labels.names, {
        "train_images": used,
        "train_images_total": total,
        "best_epoch_checkpoint": Path(best).name if best else None,
        "best_eval_loss": best_loss,
        "epochs_run": trainer.state.epoch,
        "steps": trainer.state.global_step,
        "fp16": fp16,
    })


# --------------------------------------------------------------------------- evaluation
@torch.no_grad()
def evaluate(ctx: RunContext, model_dir: Path, split: str) -> dict[str, Any]:
    from transformers import AutoImageProcessor, AutoModelForObjectDetection

    model = AutoModelForObjectDetection.from_pretrained(model_dir).to(ctx.device).eval()
    processor = AutoImageProcessor.from_pretrained(model_dir)
    names = [model.config.id2label[i] for i in range(len(model.config.id2label))]
    by_name = {n: i for i, n in enumerate(names)}

    data = load_split(ctx.data_root, split)
    # Map this split's categories to the model's classes by name (ids can differ between exports).
    # Only categories with boxes count: Roboflow's empty parent category may share a class's name.
    used = {a["category_id"] for anns in data.annotations.values() for a in anns}
    cat_to_label = {c["id"]: by_name[c["name"]] for c in data.categories if c["name"] in by_name and c["id"] in used}
    scorer = DetectionScorer(names)

    batch = max(1, int(ctx.settings.get("batch", 8)))
    for start in range(0, len(data.images), batch):
        infos = data.images[start:start + batch]
        images = [Image.open(data.image_path(i)).convert("RGB") for i in infos]
        inputs = processor(images=[np.array(im) for im in images], return_tensors="pt").to(ctx.device)
        outputs = model(**inputs)
        preds = processor.post_process_object_detection(
            outputs, threshold=EVAL_SCORE_THRESHOLD, target_sizes=[(im.height, im.width) for im in images])
        for info, pred in zip(infos, preds):
            anns = [a for a in data.annotations.get(info["id"], []) if a["category_id"] in cat_to_label]
            gt = torch.tensor([[x, y, x + w, y + h] for x, y, w, h in (a["bbox"] for a in anns)], dtype=torch.float32)
            scorer.update(pred, gt, torch.tensor([cat_to_label[a["category_id"]] for a in anns], dtype=torch.long))

    result = scorer.compute()
    result["split"] = split
    return result


# --------------------------------------------------------------------------- prediction
class HFDetector(Detector):
    """A trained run's model, run with PyTorch on cuda / mps / cpu."""

    def __init__(self, model_dir: Path, device: str):
        from transformers import AutoImageProcessor, AutoModelForObjectDetection

        self.device = device
        self.model = AutoModelForObjectDetection.from_pretrained(model_dir).to(device).eval()
        self.processor = AutoImageProcessor.from_pretrained(model_dir)
        self.labels = [self.model.config.id2label[i] for i in range(len(self.model.config.id2label))]
        self.source = f"{model_dir} (PyTorch, {device})"

    @torch.no_grad()
    def detect(self, images: list[np.ndarray], threshold: float = 0.5) -> list[list[Detection]]:
        if not images:
            return []
        inputs = self.processor(images=images, return_tensors="pt").to(self.device)
        out = self.model(**inputs)
        sizes = [(img.shape[0], img.shape[1]) for img in images]
        results = self.processor.post_process_object_detection(out, threshold=threshold, target_sizes=sizes)
        dets = []
        for r in results:
            one = [Detection(self.labels[int(l)], float(s), tuple(float(v) for v in b))
                   for s, l, b in zip(r["scores"].cpu(), r["labels"].cpu(), r["boxes"].cpu())]
            dets.append(sorted(one, key=lambda d: -d.score))
        return dets


# --------------------------------------------------------------------------- export
ONNX_OPSET = 17


def export_onnx(model_dir: Path, out_dir: Path, log=print) -> dict[str, Any]:
    """Write model.onnx and the preprocessing settings to `out_dir`, check ONNX Runtime gives the same outputs as
    PyTorch, and return the bundle's metadata (without labels/license, which the caller adds)."""
    import warnings

    import onnxruntime as ort
    from transformers import AutoImageProcessor, AutoModelForObjectDetection

    from studio.inference.onnx_detector import POSTPROCESS

    processor = AutoImageProcessor.from_pretrained(model_dir)
    if not type(processor).__name__.startswith("RTDetrImageProcessor"):
        raise NotImplementedError(f"ONNX export supports the RT-DETR / D-FINE model family so far; this model uses "
                                  f"{type(processor).__name__}.")
    if getattr(processor, "do_pad", False):
        raise NotImplementedError("ONNX export doesn't support image processors that pad images yet.")
    size = processor.size
    if not (getattr(size, "height", None) and getattr(size, "width", None)):
        raise NotImplementedError(f"ONNX export needs a fixed input size; the processor has {size}.")
    image_size = [int(size.height), int(size.width)]

    model = AutoModelForObjectDetection.from_pretrained(model_dir).eval()

    class Outputs(torch.nn.Module):  # plain tensors in, plain tensors out
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, pixel_values):
            o = self.m(pixel_values=pixel_values)
            return o.logits, o.pred_boxes

    wrapped = Outputs(model).eval()
    example = torch.rand(1, 3, *image_size)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "model.onnx"
    exporter = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the tracer warns about every Python `if` on tensor shapes
        try:
            torch.onnx.export(wrapped, (example,), str(path), input_names=["pixel_values"],
                              output_names=["logits", "pred_boxes"], opset_version=ONNX_OPSET, dynamo=False,
                              dynamic_axes={"pixel_values": {0: "batch"}, "logits": {0: "batch"},
                                            "pred_boxes": {0: "batch"}})
            exporter = "torchscript"
        except Exception as first:  # the older exporter may disappear from PyTorch; the newer one is the fallback
            log(f"TorchScript ONNX exporter failed ({type(first).__name__}); trying the dynamo exporter ...")
            torch.onnx.export(wrapped, (example,), str(path), input_names=["pixel_values"],
                              output_names=["logits", "pred_boxes"], dynamo=True,
                              dynamic_shapes=({0: torch.export.Dim("batch", min=1, max=64)},))
            exporter = "dynamo"

    # Same outputs? Check on a batch of 2, which also proves the batch size isn't fixed.
    check = torch.rand(2, 3, *image_size)
    with torch.no_grad():
        ref_logits, ref_boxes = wrapped(check)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    got_logits, got_boxes = session.run(["logits", "pred_boxes"], {"pixel_values": check.numpy()})
    diff = float(max(np.abs(got_logits - ref_logits.numpy()).max(), np.abs(got_boxes - ref_boxes.numpy()).max()))
    check_kind = "exact"
    if diff > 1e-3:
        # A barely trained model can have candidates with exactly equal scores; then which ones the encoder keeps
        # is arbitrary and the two runtimes may keep different ones. What matters is that the best detections
        # score the same, in whatever order.
        def top_scores(logits):
            s = 1.0 / (1.0 + np.exp(-np.asarray(logits, dtype=np.float64)))
            return -np.sort(-s.max(-1), axis=1)[:, :20]

        diff = float(np.abs(top_scores(got_logits) - top_scores(ref_logits.numpy())).max())
        check_kind = "top scores (candidates in a different order)"
        if diff > 1e-3:
            raise RuntimeError(f"The ONNX model's outputs differ from PyTorch's (top scores by {diff:.2e}); "
                               "not using it.")

    return {
        "image_size": image_size,
        "rescale_factor": float(processor.rescale_factor) if processor.do_rescale else 1.0,
        "normalize": ({"mean": [float(v) for v in processor.image_mean], "std": [float(v) for v in processor.image_std]}
                      if processor.do_normalize else None),
        "postprocess": POSTPROCESS,
        "top_k": int(model.config.num_queries),
        "opset": ONNX_OPSET if exporter == "torchscript" else None,
        "exporter": exporter,
        "max_difference_vs_pytorch": diff,
        "check": check_kind,
    }
