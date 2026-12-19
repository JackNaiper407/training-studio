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
from studio.plugins.frameworks.base import RunContext, TrainResult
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

    return [ToTracker(), EarlyStop()]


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
        logging_steps=max(1, min(20, steps_per_epoch)),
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
