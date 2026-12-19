"""Plug-in registry: typed entries, loading from registry/*.json, and validation (CLAUDE.md §4).

Every list the app offers (tasks, framework plug-ins, models, compute) comes from here.
JSON keys stay as in the prototype (short keys like `k`, `lic`); in Python they have
readable names via aliases, e.g. `setting.key` for `k` and `model.license_class` for `lic`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from studio.core.licenses import LicenseClass

ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_.-]*$"

TaskKind = Literal["vision", "video", "text", "llm", "tabular", "audio", "custom"]
Preset = Literal["fast", "balanced", "accurate"]
PRESETS: tuple[str, ...] = get_args(Preset)


class RegistryError(Exception):
    """One or more registry problems. `problems` lists every one, not just the first."""

    def __init__(self, problems: list[str]):
        self.problems = problems
        super().__init__("Registry is invalid:\n  - " + "\n  - ".join(problems))


class _Base(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True, protected_namespaces=())


class _Entry(_Base):
    id: str = Field(pattern=ID_PATTERN)
    name: str = Field(min_length=1)


# --------------------------------------------------------------------------- settings
class Setting(_Base):
    """One form field. Framework plug-ins and compute adapters describe their options with these,
    and the UI builds its forms from them."""

    key: str = Field(alias="k", pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")
    label: str = Field(alias="l", min_length=1)
    type: Literal["number", "select", "bool", "text"] = Field(alias="t")
    default: Any = Field(alias="d")
    options: list[Any] | None = Field(default=None, alias="o")
    min: float | None = None
    max: float | None = None
    step: float | None = Field(default=None, gt=0)
    presets: dict[Preset, Any] | None = Field(default=None, alias="p")
    tasks: list[str] | None = Field(default=None, min_length=1)
    advanced: bool = Field(default=False, alias="adv")

    @model_validator(mode="after")
    def _consistent(self) -> Setting:
        if self.type == "select" and not self.options:
            raise ValueError(f"setting '{self.key}': a select needs options (o)")
        if self.type != "select" and self.options is not None:
            raise ValueError(f"setting '{self.key}': options (o) only apply to selects")
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError(f"setting '{self.key}': min {self.min:g} is greater than max {self.max:g}")
        checks = [("default", self.default)] + [(f"preset '{p}'", v) for p, v in (self.presets or {}).items()]
        for where, value in checks:
            problem = self.problem_with(value)
            if problem:
                raise ValueError(f"setting '{self.key}': {where} {problem}")
        return self

    def problem_with(self, value: Any) -> str | None:
        """Why `value` isn't acceptable for this setting, or None if it is."""
        if self.type == "number":
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return f"must be a number, got {value!r}"
            if self.min is not None and value < self.min:
                return f"is {value:g}, below the minimum {self.min:g}"
            if self.max is not None and value > self.max:
                return f"is {value:g}, above the maximum {self.max:g}"
        elif self.type == "select":
            if self.match_option(value) is _NO_MATCH:
                return f"is {value!r}, which is not one of {self.options}"
        elif self.type == "bool":
            if not isinstance(value, bool):
                return f"must be true or false, got {value!r}"
        elif self.type == "text":
            if not isinstance(value, str):
                return f"must be text, got {value!r}"
        return None

    def match_option(self, value: Any) -> Any:
        """The option equal to `value` (640 and "640" both match 640), or _NO_MATCH."""
        for option in self.options or []:
            if value == option or str(value) == str(option):
                return option
        return _NO_MATCH

    def default_for(self, preset: str) -> Any:
        if self.presets and preset in self.presets:
            return self.presets[preset]  # type: ignore[index]
        return self.default

    def applies_to(self, task: str) -> bool:
        return self.tasks is None or task in self.tasks


_NO_MATCH = object()


def _setting_conflicts(settings: list[Setting], owner: str) -> list[str]:
    """Two settings may share a key only if they apply to different tasks."""
    problems = []
    for i, a in enumerate(settings):
        for b in settings[i + 1 :]:
            if a.key != b.key:
                continue
            overlap = a.tasks is None or b.tasks is None or set(a.tasks) & set(b.tasks)
            if overlap:
                problems.append(f"{owner}: setting '{a.key}' is defined twice for the same task")
    return problems


# --------------------------------------------------------------------------- entry types
class Task(_Entry):
    formats: list[str] = Field(min_length=1)
    metrics: list[str] = Field(min_length=1)
    kind: TaskKind


class FrameworkPlugin(_Entry):
    license: str = Field(min_length=1)
    tasks: list[str] = Field(min_length=1)
    settings: list[Setting] = Field(default_factory=list)
    # Python class that does the work, as "package.module:ClassName". None = not implemented yet;
    # the plug-in still shows in the UI and its configs validate, but `studio train` says so.
    impl: str | None = Field(default=None, pattern=r"^[A-Za-z_][\w.]*:[A-Za-z_]\w*$")

    @model_validator(mode="after")
    def _settings_fit_tasks(self) -> FrameworkPlugin:
        problems = _setting_conflicts(self.settings, f"plug-in '{self.id}'")
        for s in self.settings:
            extra = set(s.tasks or []) - set(self.tasks)
            if extra:
                problems.append(f"setting '{s.key}' is limited to tasks {sorted(extra)} that plug-in '{self.id}' doesn't support")
        if problems:
            raise ValueError("; ".join(problems))
        return self

    def fields_for(self, task: str) -> list[Setting]:
        return [s for s in self.settings if s.applies_to(task)]

    def defaults(self, task: str, preset: str = "balanced") -> dict[str, Any]:
        return {s.key: s.default_for(preset) for s in self.fields_for(task)}


class Model(_Entry):
    ref: str = Field(min_length=1)
    task: str
    plugin: str
    source: str = "Hugging Face Hub"
    license_class: LicenseClass = Field(alias="lic")
    license: str = Field(min_length=1)
    # Indicative values (CLAUDE.md §4). None = unknown.
    params: float | None = Field(default=None, ge=0)        # millions
    vram: float | None = Field(default=None, ge=0)          # GB at default settings
    speed: int | None = Field(default=None, ge=1, le=5)     # 1 slow .. 5 fast
    accuracy: float | None = Field(default=None, alias="acc", ge=0, le=1)
    pretrained_on: str = Field(default="Unknown", alias="pre")


class Adapter(_Entry):
    auto: bool = True  # False = manual (e.g. Colab: the app generates a notebook, you run it)
    impl: str | None = None  # "package.module:Class" that runs jobs; None = listed, but can't run jobs yet
    fields: list[Setting] = Field(default_factory=list)

    @model_validator(mode="after")
    def _unique_fields(self) -> Adapter:
        problems = _setting_conflicts(self.fields, f"adapter '{self.id}'")
        if problems:
            raise ValueError("; ".join(problems))
        return self


class ComputeInstance(_Entry):
    adapter: str
    gpu: str
    vram: float = Field(ge=0)
    speed: float = Field(gt=0)   # relative to the reference workstation
    cost: float = Field(default=0, ge=0)  # USD per hour
    note: str = ""
    manual: bool = False
    # The adapter's own fields (adapters[].fields), e.g. {"host": "gpu-box-2.local"}; filled by "Add backend".
    # Never credentials: those stay in env vars or config files on the machine (CLAUDE.md §4).
    config: dict[str, Any] = Field(default_factory=dict)


class Dataset(_Entry):
    task: str
    format: str
    size: int = Field(ge=0)
    classes: dict[str, int] = Field(default_factory=dict)
    split: tuple[int, int, int]  # train / validation / test, in percent
    license: str = Field(min_length=1)
    license_class: LicenseClass = Field(alias="lic")
    source: str = ""
    path: str | None = None  # where the files live on this machine (relative to the repo or absolute)
    # Classes that count as an alert when a model trained on this dataset watches video (`studio predict`),
    # e.g. cigarette + smoking but not not_smoking. None = every class.
    alert_classes: list[str] | None = None

    @field_validator("split")
    @classmethod
    def _split_is_percent(cls, v: tuple[int, int, int]) -> tuple[int, int, int]:
        if any(x < 0 for x in v) or sum(v) != 100:
            raise ValueError(f"split must be three non-negative percentages adding up to 100, got {list(v)}")
        return v

    @field_validator("classes")
    @classmethod
    def _counts_non_negative(cls, v: dict[str, int]) -> dict[str, int]:
        bad = [k for k, n in v.items() if n < 0]
        if bad:
            raise ValueError(f"class counts can't be negative: {bad}")
        return v


class Project(_Entry):
    task: str
    dataset: str = ""


GpuSpec = tuple[float, float, float]  # (vram_gb, relative_speed, usd_per_hour)

# file name -> entry type. gpus.json is a mapping, handled separately.
COLLECTIONS: dict[str, type[_Entry]] = {
    "tasks": Task,
    "plugins": FrameworkPlugin,
    "models": Model,
    "adapters": Adapter,
    "compute": ComputeInstance,
    "datasets": Dataset,
    "projects": Project,
}
KINDS: dict[str, str] = {  # singular name (used by "add entry") -> collection
    "task": "tasks",
    "plugin": "plugins",
    "model": "models",
    "adapter": "adapters",
    "compute": "compute",
    "dataset": "datasets",
    "project": "projects",
}


# --------------------------------------------------------------------------- registry
class Registry(_Base):
    tasks: list[Task] = Field(default_factory=list)
    plugins: list[FrameworkPlugin] = Field(default_factory=list)
    models: list[Model] = Field(default_factory=list)
    adapters: list[Adapter] = Field(default_factory=list)
    compute: list[ComputeInstance] = Field(default_factory=list)
    datasets: list[Dataset] = Field(default_factory=list)
    projects: list[Project] = Field(default_factory=list)
    gpus: dict[str, GpuSpec] = Field(default_factory=dict)

    # lookups (None when missing)
    def task(self, id: str) -> Task | None:
        return _find(self.tasks, id)

    def plugin(self, id: str) -> FrameworkPlugin | None:
        return _find(self.plugins, id)

    def model(self, id: str) -> Model | None:
        return _find(self.models, id)

    def adapter(self, id: str) -> Adapter | None:
        return _find(self.adapters, id)

    def compute_instance(self, id: str) -> ComputeInstance | None:
        return _find(self.compute, id)

    def dataset(self, id: str) -> Dataset | None:
        return _find(self.datasets, id)

    def project(self, id: str) -> Project | None:
        return _find(self.projects, id)

    def models_for(self, task: str) -> list[Model]:
        return [m for m in self.models if m.task == task]

    def problems(self) -> list[str]:
        """Cross-reference problems: duplicate ids and references to things that don't exist."""
        return _cross_check(self)

    def with_entry(self, kind: str, data: dict[str, Any]) -> Registry:
        """A new registry with one entry added, after validating it (the "Validate and add" path).
        Raises RegistryError listing every problem."""
        coll = KINDS.get(kind)
        if coll is None:
            raise RegistryError([f"unknown entry type '{kind}'; use one of {sorted(KINDS)}"])
        entry_type = COLLECTIONS[coll]
        try:
            entry = entry_type.model_validate(data)
        except ValidationError as e:
            raise RegistryError(_format_errors(e, f"new {kind}")) from None
        updated = self.model_copy(update={coll: [*getattr(self, coll), entry]})
        problems = updated.problems()
        if problems:
            raise RegistryError(problems)
        return updated

    def to_json_files(self) -> dict[str, Any]:
        """File name -> JSON-ready data, with the original short keys."""
        out: dict[str, Any] = {
            name: [e.model_dump(by_alias=True, exclude_none=True) for e in getattr(self, name)]
            for name in COLLECTIONS
        }
        out["gpus"] = {k: list(v) for k, v in self.gpus.items()}
        return out


def _find(items: list[Any], id: str) -> Any:
    return next((x for x in items if x.id == id), None)


def _cross_check(reg: Registry) -> list[str]:
    p: list[str] = []
    for name in COLLECTIONS:
        seen: set[str] = set()
        for e in getattr(reg, name):
            if e.id in seen:
                p.append(f"{name}: duplicate id '{e.id}'")
            seen.add(e.id)

    task_ids = {t.id for t in reg.tasks}
    for pl in reg.plugins:
        for t in pl.tasks:
            if t not in task_ids:
                p.append(f"plugins[{pl.id}]: unknown task '{t}'")
    for m in reg.models:
        pl = reg.plugin(m.plugin)
        if m.task not in task_ids:
            p.append(f"models[{m.id}]: unknown task '{m.task}'")
        if pl is None:
            p.append(f"models[{m.id}]: unknown plug-in '{m.plugin}'")
        elif m.task not in pl.tasks:
            p.append(f"models[{m.id}]: plug-in '{pl.id}' can't train task '{m.task}' (it supports {pl.tasks})")
    for c in reg.compute:
        if reg.adapter(c.adapter) is None:
            p.append(f"compute[{c.id}]: unknown adapter '{c.adapter}'")
    for d in reg.datasets:
        t = reg.task(d.task)
        if t is None:
            p.append(f"datasets[{d.id}]: unknown task '{d.task}'")
        elif d.format not in t.formats:
            p.append(f"datasets[{d.id}]: format '{d.format}' isn't one of task '{t.id}' formats {t.formats}")
        unknown = sorted(set(d.alert_classes or []) - set(d.classes)) if d.classes else []
        if unknown:
            p.append(f"datasets[{d.id}]: alert_classes {unknown} aren't among its classes {sorted(d.classes)}")
    for pr in reg.projects:
        if pr.task not in task_ids:
            p.append(f"projects[{pr.id}]: unknown task '{pr.task}'")
        if pr.dataset:
            d = reg.dataset(pr.dataset)
            if d is None:
                p.append(f"projects[{pr.id}]: unknown dataset '{pr.dataset}'")
            elif d.task != pr.task:
                p.append(f"projects[{pr.id}]: dataset '{d.id}' is for task '{d.task}', but the project is '{pr.task}'")
    for name, spec in reg.gpus.items():
        vram, speed, cost = spec
        if vram <= 0 or speed <= 0 or cost < 0:
            p.append(f"gpus[{name}]: needs vram > 0, speed > 0 and cost >= 0, got {list(spec)}")
    return p


def _format_errors(e: ValidationError, where: str) -> list[str]:
    out = []
    for err in e.errors():
        loc = ".".join(str(x) for x in err["loc"])
        msg = err["msg"].removeprefix("Value error, ")
        out.append(f"{where}{' → ' + loc if loc else ''}: {msg}")
    return out


# --------------------------------------------------------------------------- loading
def default_registry_dir() -> Path:
    """$STUDIO_REGISTRY if set, otherwise the repo's registry/ folder."""
    env = os.environ.get("STUDIO_REGISTRY")
    return Path(env) if env else Path(__file__).resolve().parents[2] / "registry"


def load_registry(directory: str | Path | None = None) -> Registry:
    """Load and validate registry/*.json. Raises RegistryError listing every problem found."""
    directory = Path(directory) if directory else default_registry_dir()
    if not directory.is_dir():
        raise RegistryError([f"registry folder not found: {directory}"])

    problems: list[str] = []
    data: dict[str, Any] = {}
    for name, entry_type in COLLECTIONS.items():
        raw = _read_json(directory / f"{name}.json", default=[], problems=problems)
        if not isinstance(raw, list):
            problems.append(f"{name}.json: expected a list of entries")
            continue
        entries = []
        for i, item in enumerate(raw):
            label = f"{name}.json[{item.get('id', i) if isinstance(item, dict) else i}]"
            try:
                entries.append(entry_type.model_validate(item))
            except ValidationError as e:
                problems.extend(_format_errors(e, label))
        data[name] = entries

    gpus = _read_json(directory / "gpus.json", default={}, problems=problems)
    try:
        data["gpus"] = Registry.model_validate({"gpus": gpus}).gpus
    except ValidationError as e:
        problems.extend(_format_errors(e, "gpus.json"))

    reg = Registry(**data)
    problems.extend(reg.problems())
    if problems:
        raise RegistryError(problems)
    return reg


def _read_json(path: Path, default: Any, problems: list[str]) -> Any:
    if not path.exists():
        return default
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        problems.append(f"{path.name}: not valid JSON ({e})")
        return default
