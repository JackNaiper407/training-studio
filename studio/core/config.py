"""Run config: the YAML file behind `studio train config.yaml` (CLAUDE.md D7).

The UI produces these and the CLI runs them, on any machine and any compute backend.
A config names things from the registry by id, or describes a model / dataset inline,
so it also works for models and data that aren't in the registry.

    version: 1
    task: detection
    model: rtdetr18              # registry id, or {ref, plugin, license, lic}
    dataset: smoking             # registry id, or {name, path, format, license, lic}
    data_path: data/smoking      # where the files are (overrides the registry dataset's path)
    compute: local
    device: auto                 # auto | cuda | mps | cpu
    preset: balanced             # fast | balanced | accurate
    settings: {batch: 4}         # overrides; everything else comes from the plug-in's defaults
    subset: 300                  # optional: train on 300 random training images (or a fraction, 0.25)
    classes: [cigarette, smoking]  # optional (detection): train only these classes; other boxes are left out
    start_from: runs/my-run-...  # optional (detection): begin from this finished run's trained model
    extra_train:                 # optional: more training images from other COCO folders (e.g. hard negatives)
      - {path: data/hard-negatives/smoking, license: "Frames from your own videos", lic: grey}
    tracking: auto               # auto | mlflow | none (a metrics.jsonl file is always written)

Relative paths (data_path, output_dir) are relative to the folder `studio` is run from.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveInt, ValidationError

from studio.core.licenses import DESCRIPTION, LicenseClass, needs_export_confirmation, worst
from studio.core.registry import (
    ComputeInstance,
    FrameworkPlugin,
    Preset,
    Registry,
    Task,
    _format_errors,
)

Device = Literal["auto", "cuda", "mps", "cpu"]


class ConfigError(Exception):
    """One or more problems with a run config. `problems` lists every one."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("Run config is invalid:\n  - " + "\n  - ".join(problems))


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True, protected_namespaces=())


class ModelRef(_Base):
    """A model that isn't (or needn't be) in the registry."""

    ref: str = Field(min_length=1)       # e.g. a Hugging Face id or a weights file
    plugin: str
    name: str | None = None
    license: str = "Unknown (check the model card)"
    license_class: LicenseClass = Field(default="grey", alias="lic")


class DatasetRef(_Base):
    """A dataset that isn't (or needn't be) in the registry."""

    path: str = Field(min_length=1)
    format: str
    name: str | None = None
    license: str = "Unknown"
    license_class: LicenseClass = Field(default="grey", alias="lic")


class ExtraData(_Base):
    """More training images: another COCO JSON folder whose train split is added to the dataset's (detection only).
    Its classes are matched by name; images without boxes teach the model what is *not* a detection
    (hard negatives, e.g. frames from false alarms). Validation and test stay the dataset's own."""
    path: str = Field(min_length=1)
    name: str | None = None
    license: str = "Unknown"
    license_class: LicenseClass = Field(default="grey", alias="lic")


class BakeOff(_Base):
    """Also train these models briefly on a slice of the data, for a quick comparison."""

    fraction: float = Field(default=0.2, gt=0, le=1)
    models: list[str | ModelRef] = Field(min_length=1)


class RunConfig(_Base):
    version: Literal[1] = 1
    name: str | None = None
    project: str | None = None
    task: str
    model: str | ModelRef
    dataset: str | DatasetRef
    data_path: str | None = None
    compute: str = "local"
    device: Device = "auto"
    preset: Preset = "balanced"
    settings: dict[str, Any] = Field(default_factory=dict)
    # Train on part of the training images: a count (300) or a fraction (0.25). Validation and test
    # stay whole, so scores stay comparable with full runs. The same seed picks the same images.
    subset: PositiveInt | Annotated[float, Field(gt=0, lt=1)] | None = None
    # Detection: train only these classes. Boxes of the dataset's other classes are left out everywhere (train,
    # validation, test); their images stay, as pictures with nothing of these classes in them.
    classes: list[Annotated[str, Field(min_length=1)]] | None = Field(default=None, min_length=1)
    extra_train: list[ExtraData] = Field(default_factory=list)
    # Detection: a finished run folder. Training begins from its trained model instead of the model's download,
    # to improve it with more data (keep its data in too: training on new data alone makes it forget). The model
    # must be the same one the run trained (same architecture).
    start_from: str | None = Field(default=None, min_length=1)
    bake_off: BakeOff | None = None
    seed: int = 42
    output_dir: str = "runs"
    tracking: Literal["auto", "mlflow", "none"] = "auto"  # auto = MLflow when it's installed


# --------------------------------------------------------------------------- YAML
def parse_run_config(data: Any, source: str = "config") -> RunConfig:
    if not isinstance(data, dict):
        raise ConfigError([f"{source}: expected a mapping of settings at the top level"])
    try:
        return RunConfig.model_validate(data)
    except ValidationError as e:
        raise ConfigError(_format_errors(e, source)) from None


def load_run_config(path: str | Path) -> RunConfig:
    path = Path(path)
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ConfigError([f"config file not found: {path}"]) from None
    except yaml.YAMLError as e:
        raise ConfigError([f"{path.name}: not valid YAML ({e})"]) from None
    return parse_run_config(data, path.name)


def dump_run_config(cfg: RunConfig) -> str:
    data = cfg.model_dump(by_alias=True, exclude_none=True)
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True)


# --------------------------------------------------------------------------- resolution
@dataclass
class ResolvedModel:
    id: str | None  # registry id, or None for an inline model
    name: str
    ref: str
    plugin: str
    license: str
    license_class: str


@dataclass
class ResolvedDataset:
    id: str | None
    name: str
    path: str | None
    format: str
    license: str
    license_class: str
    alert_classes: list[str] | None = None  # classes that raise an alert in video (registry datasets)


@dataclass
class ResolvedRun:
    """A config checked against the registry, with every setting filled in."""

    config: RunConfig
    task: Task
    plugin: FrameworkPlugin
    model: ResolvedModel
    dataset: ResolvedDataset
    compute: ComputeInstance
    settings: dict[str, Any]
    license_class: str
    bake_off: list[ResolvedModel] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    extra_train: list[ExtraData] = field(default_factory=list)

    @property
    def needs_export_confirmation(self) -> bool:
        return needs_export_confirmation(self.license_class)


def resolve_run(cfg: RunConfig, reg: Registry) -> ResolvedRun:
    """Check `cfg` against the registry and fill in defaults. Raises ConfigError listing every problem."""
    p: list[str] = []
    warnings: list[str] = []

    task = reg.task(cfg.task)
    if task is None:
        raise ConfigError([f"task: unknown task '{cfg.task}'; known tasks: {[t.id for t in reg.tasks]}"])

    if cfg.project is not None:
        project = reg.project(cfg.project)
        if project is None:
            p.append(f"project: unknown project '{cfg.project}'")
        elif project.task != task.id:
            p.append(f"project: '{project.id}' is a '{project.task}' project, but the config's task is '{task.id}'")

    model, plugin = _resolve_model(cfg.model, task, reg, "model", p)

    dataset = _resolve_dataset(cfg, task, reg, p)
    if dataset is not None and not dataset.path:
        warnings.append("No data path set (data_path). It's needed before training can start.")

    compute = reg.compute_instance(cfg.compute)
    if compute is None:
        p.append(f"compute: unknown compute '{cfg.compute}'; known: {[c.id for c in reg.compute]}")
    elif compute.manual:
        warnings.append(f"Compute '{compute.name}' is run by hand: you'll get a notebook to run yourself.")

    settings: dict[str, Any] = {}
    if plugin is not None:
        settings = _resolve_settings(cfg, plugin, task, p)

    bake: list[ResolvedModel] = []
    for i, m in enumerate(cfg.bake_off.models if cfg.bake_off else []):
        resolved, _ = _resolve_model(m, task, reg, f"bake_off.models[{i}]", p)
        if resolved is not None:
            bake.append(resolved)

    if cfg.classes is not None:
        if task.id != "detection":
            p.append(f"classes: choosing classes works for detection for now, not '{task.id}'")
        if len(set(cfg.classes)) != len(cfg.classes):
            p.append("classes: a class is listed twice")
        known = reg.dataset(cfg.dataset).classes if isinstance(cfg.dataset, str) and reg.dataset(cfg.dataset) else None
        if known:
            unknown = [c for c in cfg.classes if c not in known]
            if unknown:
                p.append(f"classes: {unknown} aren't classes of the dataset; it has {sorted(known)}")
        if dataset is not None and dataset.alert_classes:
            dataset.alert_classes = [c for c in dataset.alert_classes if c in cfg.classes] or None

    if cfg.start_from is not None:
        if task.id != "detection":
            p.append(f"start_from: continuing from a trained model works for detection for now, not '{task.id}'")
        if compute is not None and compute.adapter != "local":
            p.append(f"start_from: only works on This machine for now (the trained model isn't sent to "
                     f"'{compute.name}')")

    if cfg.extra_train:
        if dataset is not None and dataset.format != "COCO JSON":
            p.append(f"extra_train: only works with COCO JSON detection datasets for now, not '{dataset.format}'")
        if compute is not None and compute.adapter != "local":
            p.append(f"extra_train: only works on This machine for now (the extra folders aren't sent to "
                     f"'{compute.name}')")

    if p:
        raise ConfigError(p)
    assert model and plugin and dataset and compute  # guaranteed when there are no problems

    lic = worst(model.license_class, dataset.license_class, *(x.license_class for x in cfg.extra_train))
    if lic != "green":
        reasons = [
            f"the model is {model.license}" if model.license_class != "green" else "",
            f"the dataset is {dataset.license}" if dataset.license_class != "green" else "",
            *(f"the extra training images ({x.name or x.path}) are {x.license}" for x in cfg.extra_train
              if x.license_class != "green"),
        ]
        warnings.append(
            f'This run will be marked "{DESCRIPTION[lic]}" because {" and ".join(r for r in reasons if r)}. '
            "You can still train it; exports will ask for confirmation."
        )
    return ResolvedRun(cfg, task, plugin, model, dataset, compute, settings, lic, bake, warnings, list(cfg.extra_train))


def _resolve_model(
    m: str | ModelRef, task: Task, reg: Registry, where: str, p: list[str]
) -> tuple[ResolvedModel | None, FrameworkPlugin | None]:
    if isinstance(m, str):
        entry = reg.model(m)
        if entry is None:
            known = [x.id for x in reg.models_for(task.id)]
            p.append(f"{where}: unknown model '{m}'; models for '{task.id}': {known}")
            return None, None
        if entry.task not in (task.id, "custom"):
            p.append(f"{where}: model '{entry.id}' is for task '{entry.task}', not '{task.id}'")
        resolved = ResolvedModel(entry.id, entry.name, entry.ref, entry.plugin, entry.license, entry.license_class)
    else:
        resolved = ResolvedModel(None, m.name or m.ref, m.ref, m.plugin, m.license, m.license_class)

    plugin = reg.plugin(resolved.plugin)
    if plugin is None:
        p.append(f"{where}: unknown plug-in '{resolved.plugin}'")
        return resolved, None
    if task.id not in plugin.tasks:
        p.append(f"{where}: plug-in '{plugin.id}' can't train task '{task.id}' (it supports {plugin.tasks})")
        return resolved, None
    return resolved, plugin


def _resolve_dataset(cfg: RunConfig, task: Task, reg: Registry, p: list[str]) -> ResolvedDataset | None:
    d = cfg.dataset
    if isinstance(d, str):
        entry = reg.dataset(d)
        if entry is None:
            known = [x.id for x in reg.datasets if x.task == task.id]
            p.append(f"dataset: unknown dataset '{d}'; datasets for '{task.id}': {known}")
            return None
        if entry.task != task.id and task.kind != "custom":
            p.append(f"dataset: '{entry.id}' is for task '{entry.task}', not '{task.id}'")
        return ResolvedDataset(
            entry.id, entry.name, cfg.data_path or entry.path, entry.format, entry.license, entry.license_class,
            entry.alert_classes,
        )
    if d.format not in task.formats and task.kind != "custom":
        p.append(f"dataset: format '{d.format}' isn't supported for '{task.id}'; use one of {task.formats}")
    return ResolvedDataset(None, d.name or Path(d.path).name, cfg.data_path or d.path, d.format, d.license, d.license_class)


def _resolve_settings(cfg: RunConfig, plugin: FrameworkPlugin, task: Task, p: list[str]) -> dict[str, Any]:
    fields = {f.key: f for f in plugin.fields_for(task.id)}
    settings = plugin.defaults(task.id, cfg.preset)
    for key, value in cfg.settings.items():
        f = fields.get(key)
        if f is None:
            p.append(f"settings.{key}: '{plugin.id}' has no setting '{key}' for '{task.id}'; known: {sorted(fields)}")
            continue
        problem = f.problem_with(value)
        if problem:
            p.append(f"settings.{key}: {problem}")
            continue
        settings[key] = f.match_option(value) if f.type == "select" else value
    return settings
