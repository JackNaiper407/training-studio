"""What every Hugging Face task module shares: the Trainer set-up, live progress, clean stop and resume,
early stopping, and keeping the epoch with the lowest validation loss (CLAUDE.md §7: reloaded by hand, not with
load_best_model_at_end).
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from typing import Any, Callable

from studio.plugins.frameworks.base import RunContext, StopRequested
from studio.runner.resume import checkpoint_step


def callbacks(ctx: RunContext, patience: int):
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


def use_fp16(ctx: RunContext) -> bool:
    fp16 = bool(ctx.settings.get("fp16")) and ctx.device == "cuda"
    if ctx.settings.get("fp16") and not fp16:
        ctx.log(f"Mixed precision (fp16) is only used on NVIDIA GPUs; training in full precision on {ctx.device}.")
    return fp16


def fit(ctx: RunContext, model, train_ds, valid_ds, collate: Callable, reload: Callable[[str], Any],
        save_extra: Callable[[Path], None], **arg_overrides: Any) -> tuple[Path, dict[str, Any]]:
    """Train with the HF Trainer, then save the best epoch's weights to <run>/model (plus whatever `save_extra`
    writes there, e.g. the image processor). `reload(checkpoint_dir)` loads a checkpoint's model.
    Returns (model folder, info for run.json). Raises StopRequested after a clean stop."""
    from transformers import Trainer, TrainingArguments

    s = ctx.settings
    fp16 = use_fp16(ctx)
    batch = int(s["batch"])
    steps_per_epoch = max(1, -(-len(train_ds) // batch))
    ckpt_dir = ctx.run_dir / "checkpoints"
    kwargs: dict[str, Any] = dict(
        output_dir=str(ckpt_dir),
        num_train_epochs=float(s["epochs"]),
        per_device_train_batch_size=batch,
        per_device_eval_batch_size=batch,
        learning_rate=float(s["lr"]),
        weight_decay=float(s.get("wd", 1e-4)),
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
    kwargs.update(arg_overrides)
    trainer = Trainer(model=model, args=TrainingArguments(**kwargs), train_dataset=train_ds, eval_dataset=valid_ds,
                      data_collator=collate, callbacks=callbacks(ctx, int(s.get("patience", 0))))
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
        reload(best).save_pretrained(model_dir)
    else:
        trainer.model.save_pretrained(model_dir)
    save_extra(model_dir)
    shutil.rmtree(ckpt_dir, ignore_errors=True)  # weights are large; the best one is in model/
    return model_dir, {
        "best_epoch_checkpoint": Path(best).name if best else None,
        "best_eval_loss": trainer.state.best_metric,
        "epochs_run": trainer.state.epoch,
        "steps": trainer.state.global_step,
        "fp16": fp16,
    }
