// The Train screen's logic, kept apart from React so it can be tested: which settings a plug-in shows for a
// task, what a preset sets them to, and the run config the form produces (CLAUDE.md §4: the UI builds the
// settings form from the registry, never from a hard-coded list).

import type { Model, Plugin, Preset, RunView, Setting, SettingValue } from "./types";

export const PRESETS: { id: Preset; label: string; hint: string }[] = [
  { id: "fast", label: "Fast", hint: "Quick result, lower accuracy" },
  { id: "balanced", label: "Balanced", hint: "Good default" },
  { id: "accurate", label: "Accurate", hint: "Longest training, best scores" },
];

export type LicenseFilter = "any" | "commercial" | "no-restrictive";

export const LICENSE_FILTERS: { id: LicenseFilter; label: string }[] = [
  { id: "any", label: "Any license" },
  { id: "commercial", label: "Commercial-safe only" },
  { id: "no-restrictive", label: "No copyleft or non-commercial" },
];

/** The settings a plug-in offers for a task (entries without `tasks` apply to every task). */
export function settingsFor(plugin: Plugin | undefined, task: string): Setting[] {
  if (!plugin) return [];
  return plugin.settings.filter((s) => !s.tasks || s.tasks.includes(task));
}

export function presetValue(s: Setting, preset: Preset): SettingValue {
  return s.p?.[preset] ?? s.d;
}

export function isAdvanced(s: Setting): boolean {
  return Boolean(s.adv);
}

/** The value the form shows: what the user typed, else the preset's value. */
export function currentValue(s: Setting, preset: Preset, values: Record<string, SettingValue>): SettingValue {
  return s.k in values ? values[s.k] : presetValue(s, preset);
}

/** Only the settings that differ from the preset go into the config, like a hand-written one. */
export function overrides(fields: Setting[], preset: Preset, values: Record<string, SettingValue>) {
  const out: Record<string, SettingValue> = {};
  for (const s of fields) {
    if (s.k in values && values[s.k] !== presetValue(s, preset)) out[s.k] = values[s.k];
  }
  return out;
}

/** Turn a typed value into the setting's type ("12" -> 12 for numbers, "640" -> 640 for numeric options). */
export function coerce(s: Setting, raw: string | boolean): SettingValue {
  if (s.t === "bool") return Boolean(raw);
  if (s.t === "number") {
    const n = Number(raw);
    return raw === "" || Number.isNaN(n) ? String(raw) : n;
  }
  if (s.t === "select") {
    const hit = (s.o ?? []).find((o) => String(o) === String(raw));
    return hit ?? String(raw);
  }
  return String(raw);
}

/** "300" -> 300, "0.25" -> 0.25, "25%" -> 0.25, "" -> undefined. Anything else is passed on as text so the
 *  backend explains what's wrong with it. */
export function parseSubset(raw: string): number | string | undefined {
  const t = raw.trim();
  if (!t) return undefined;
  if (t.endsWith("%")) {
    const n = Number(t.slice(0, -1));
    return Number.isFinite(n) ? n / 100 : t;
  }
  const n = Number(t);
  return Number.isFinite(n) ? n : t;
}

export function licenseAllowed(model: Pick<Model, "lic">, filter: LicenseFilter): boolean {
  if (filter === "commercial") return model.lic === "green";
  if (filter === "no-restrictive") return model.lic === "green" || model.lic === "grey";
  return true;
}

export interface TrainForm {
  name: string;
  project: string | null;
  task: string;
  dataset: string;
  model: string;
  compute: string;
  preset: Preset;
  values: Record<string, SettingValue>;
  subset: string;
  /** Extra training folders (the dataset's hard negatives, when ticked): `extra_train` in the config. */
  extraTrain?: { path: string; name?: string; license: string; lic: string }[];
  /** Detection: train only these classes (`classes` in the config). Unset or empty = all of the dataset's. */
  classes?: string[];
  /** Detection: begin from this finished run's trained model (`start_from`, the run folder). */
  startFrom?: string;
}

export type ExtraTrain = NonNullable<TrainForm["extraTrain"]>[number];

/** The form's extra training folders with `entry` added (on) or taken out (off), matched by path. */
export function toggleExtra(list: TrainForm["extraTrain"], entry: ExtraTrain, on: boolean): ExtraTrain[] {
  const rest = (list ?? []).filter((x) => x.path !== entry.path);
  return on ? [...rest, entry] : rest;
}

/** Settings for "Train more from this model": a shorter, gentler training than the first one (it already knows
 *  the task), unless the plug-in has no such settings. */
export const CONTINUE_SETTINGS: Record<string, SettingValue> = { epochs: 15, lr: 0.00002, warmup: 100 };

/** The run config sent to the backend: the same shape as configs/examples/*.yaml. */
export function buildConfig(form: TrainForm, fields: Setting[]): Record<string, unknown> {
  const cfg: Record<string, unknown> = {
    task: form.task,
    model: form.model,
    dataset: form.dataset,
    compute: form.compute,
    preset: form.preset,
    settings: overrides(fields, form.preset, form.values),
  };
  const name = form.name.trim();
  if (name) cfg.name = name;
  if (form.project) cfg.project = form.project;
  const subset = parseSubset(form.subset);
  if (subset !== undefined) cfg.subset = subset;
  if (form.extraTrain?.length) cfg.extra_train = form.extraTrain;
  if (form.classes?.length) cfg.classes = form.classes;
  if (form.startFrom) cfg.start_from = form.startFrom;
  return cfg;
}

/** A form filled in from an earlier run (the Duplicate button). */
export function formFromRun(run: RunView, project: string | null): Partial<TrainForm> {
  const out: Partial<TrainForm> = { project };
  if (run.task) out.task = run.task;
  if (run.model?.id) out.model = run.model.id;
  if (run.dataset?.id) out.dataset = run.dataset.id;
  if (run.compute) out.compute = run.compute;
  if (run.preset) out.preset = run.preset;
  if (run.settings) out.values = { ...run.settings };
  out.subset = run.subset == null ? "" : String(run.subset);
  out.classes = run.classes?.length ? [...run.classes] : undefined;
  out.extraTrain = (run.extra_train ?? []).map((x) => ({ path: x.path, name: x.name, license: x.license ?? "Unknown", lic: x.lic ?? "grey" }));
  out.startFrom = run.start_from ?? undefined;
  out.name = run.name ? `${run.name}-copy` : "";
  return out;
}

/** A form that improves `run`'s trained model: same model, data and classes, starting from its weights, with a
 *  shorter and gentler training (CONTINUE_SETTINGS, only for settings the plug-in has). */
export function continueFromRun(run: RunView, project: string | null, fields: Setting[]): Partial<TrainForm> {
  const out = formFromRun(run, project);
  const keys = new Set(fields.map((f) => f.k));
  const gentle = Object.fromEntries(Object.entries(CONTINUE_SETTINGS).filter(([k]) => keys.has(k)));
  return { ...out, startFrom: run.path, compute: "local", values: { ...(out.values ?? {}), ...gentle }, name: run.name ? `${run.name}-more` : "" };
}
