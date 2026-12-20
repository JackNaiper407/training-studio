// Train: task → dataset → model → compute → preset and settings → estimate → Start (CLAUDE.md §5).
// Every choice comes from the registry and the backend; the settings form is generated from the plug-in's
// settings list.

import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Check, ChevronDown, Code2, RotateCcw, Search, TrendingUp } from "lucide-react";
import { useEffect, useMemo, useRef, useState } from "react";
import { useNavigate, useSearchParams } from "react-router";
import { Badge, Button, Card, cn, inputClass, Label, LicenseBadge, Notice, PageHead, Spinner } from "@/components/ui";
import { api, ApiError } from "@/lib/api";
import { useCompute, useDatasets, useProject, useRegistry } from "@/lib/queries";
import {
  buildConfig,
  coerce,
  continueFromRun,
  currentValue,
  formFromRun,
  isAdvanced,
  LICENSE_FILTERS,
  licenseAllowed,
  type LicenseFilter,
  PRESETS,
  presetValue,
  settingsFor,
  toggleExtra,
  type TrainForm,
} from "@/lib/settings";
import type { Model, Plugin, Registry, Setting, SettingValue } from "@/lib/types";

function useDebounced<T>(value: T, ms: number): T {
  const [v, setV] = useState(value);
  useEffect(() => {
    const t = setTimeout(() => setV(value), ms);
    return () => clearTimeout(t);
  }, [value, ms]);
  return v;
}

function canTrain(model: Model | undefined, plugins: Plugin[]) {
  return Boolean(model && plugins.find((p) => p.id === model.plugin)?.impl);
}

/** The starting form for a project: its task and dataset, the first recommended model that can train. */
function defaultsFor(reg: Registry, task: string, dataset?: string): Pick<TrainForm, "task" | "dataset" | "model" | "values"> {
  const datasets = reg.datasets.filter((d) => d.task === task);
  const models = reg.models.filter((m) => m.task === task);
  const model =
    models.find((m) => m.source === "Recommended" && canTrain(m, reg.plugins) && m.lic === "green") ??
    models.find((m) => canTrain(m, reg.plugins)) ??
    models[0];
  return {
    task,
    dataset: datasets.find((d) => d.id === dataset)?.id ?? datasets[0]?.id ?? "",
    model: model?.id ?? "",
    values: {},
  };
}

function SettingField({
  s,
  preset,
  values,
  onChange,
  onReset,
}: {
  s: Setting;
  preset: TrainForm["preset"];
  values: Record<string, SettingValue>;
  onChange: (v: SettingValue) => void;
  onReset: () => void;
}) {
  const id = `set-${s.k}`;
  const value = currentValue(s, preset, values);
  const changed = s.k in values && values[s.k] !== presetValue(s, preset);
  return (
    <div>
      {s.t === "bool" ? (
        <label htmlFor={id} className="flex min-h-11 cursor-pointer items-center gap-3 rounded-lg border border-line px-3">
          <input id={id} type="checkbox" className="size-5 accent-acc" checked={Boolean(value)} onChange={(e) => onChange(e.target.checked)} />
          <span>{s.l}</span>
        </label>
      ) : (
        <>
          <Label htmlFor={id}>{s.l}</Label>
          {s.t === "select" ? (
            <select id={id} className={inputClass} value={String(value)} onChange={(e) => onChange(coerce(s, e.target.value))}>
              {(s.o ?? []).map((o) => (
                <option key={String(o)} value={String(o)}>
                  {String(o)}
                </option>
              ))}
            </select>
          ) : (
            <input
              id={id}
              className={inputClass}
              type={s.t === "number" ? "number" : "text"}
              min={s.min}
              max={s.max}
              step={s.step ?? "any"}
              value={String(value)}
              onChange={(e) => onChange(coerce(s, e.target.value))}
            />
          )}
        </>
      )}
      <div className="mt-1 flex min-h-5 items-center gap-2 text-[13px] text-mute">
        {changed ? (
          <>
            <span>Preset: {String(presetValue(s, preset))}</span>
            <button type="button" className="inline-flex items-center gap-1 underline" onClick={onReset}>
              <RotateCcw className="size-3" aria-hidden /> reset
            </button>
          </>
        ) : null}
      </div>
    </div>
  );
}

function ChoiceRow({
  checked,
  disabled,
  onSelect,
  children,
  name,
  value,
}: {
  checked: boolean;
  disabled?: boolean;
  onSelect: () => void;
  children: React.ReactNode;
  name: string;
  value: string;
}) {
  return (
    <label
      className={cn(
        "flex cursor-pointer items-start gap-3 rounded-lg border p-3 transition-colors",
        checked ? "border-acc ring-1 ring-acc" : "border-line hover:border-mute",
        disabled && "cursor-not-allowed opacity-60 hover:border-line",
      )}
    >
      <input type="radio" name={name} value={value} className="mt-1 size-4 accent-acc" checked={checked} disabled={disabled} onChange={onSelect} />
      <div className="min-w-0 flex-1">{children}</div>
    </label>
  );
}

const hn = (n: number) => `${n.toLocaleString()} frame${n === 1 ? "" : "s"}`;

export default function Train() {
  const reg = useRegistry();
  const datasetsQ = useDatasets();
  const computeQ = useCompute();
  const { project } = useProject();
  const [params, setParams] = useSearchParams();
  const fromRun = params.get("from");
  const continuing = Boolean(fromRun) && params.get("continue") === "1"; // "Train more from this model"
  const navigate = useNavigate();
  const qc = useQueryClient();

  const [form, setForm] = useState<TrainForm | null>(null);
  const [advanced, setAdvanced] = useState(false);
  const [modelSearch, setModelSearch] = useState("");
  const [licFilter, setLicFilter] = useState<LicenseFilter>("any");
  const [showYaml, setShowYaml] = useState(false);
  const initFor = useRef<string | null>(null);

  const runQ = useQuery({ queryKey: ["run", fromRun], queryFn: () => api.run(fromRun!), enabled: Boolean(fromRun) });

  // Fill the form: from a run being duplicated, else from the project's task and dataset.
  useEffect(() => {
    if (!reg.data) return;
    const key = fromRun ? `run:${fromRun}:${continuing}` : `project:${project?.id ?? ""}`;
    if (initFor.current === key) return;
    if (fromRun) {
      if (!runQ.data) return;
      const base = defaultsFor(reg.data, runQ.data.task ?? project?.task ?? "detection");
      const runModel = reg.data.models.find((m) => m.id === runQ.data!.model?.id);
      const runFields = settingsFor(reg.data.plugins.find((p) => p.id === runModel?.plugin), runQ.data.task ?? "");
      const from = continuing ? continueFromRun(runQ.data, project?.id ?? null, runFields) : formFromRun(runQ.data, project?.id ?? null);
      setForm({ name: "", project: project?.id ?? null, compute: "local", preset: "balanced", subset: "", ...base, ...from } as TrainForm);
    } else {
      const task = project?.task ?? reg.data.tasks[0]?.id ?? "detection";
      setForm({ name: "", project: project?.id ?? null, compute: "local", preset: "balanced", subset: "", ...defaultsFor(reg.data, task, project?.dataset) });
    }
    initFor.current = key;
  }, [reg.data, runQ.data, fromRun, continuing, project]);

  // Switching project starts a fresh form (and forgets a duplicated run).
  const lastProject = useRef(project?.id);
  useEffect(() => {
    if (lastProject.current !== project?.id) {
      lastProject.current = project?.id;
      if (fromRun) setParams({}, { replace: true });
      initFor.current = null;
    }
  }, [project?.id, fromRun, setParams]);

  const registry = reg.data;
  const model = registry?.models.find((m) => m.id === form?.model);
  const plugin = registry?.plugins.find((p) => p.id === model?.plugin);
  const fields = useMemo(() => settingsFor(plugin, form?.task ?? ""), [plugin, form?.task]);
  const config = form && form.model && form.dataset ? buildConfig(form, fields) : null;
  const configKey = useDebounced(config ? JSON.stringify(config) : "", 350);

  const check = useQuery({
    queryKey: ["check", configKey],
    queryFn: () => api.checkConfig(JSON.parse(configKey)),
    enabled: Boolean(configKey),
    placeholderData: keepPreviousData,
    retry: false,
  });
  const pending = Boolean(config) && JSON.stringify(config) !== configKey;

  const notebook = useMutation({ mutationFn: () => api.colabNotebook(config!) });
  const start = useMutation({
    mutationFn: () => api.createRun(config!),
    onSuccess: (run) => {
      qc.invalidateQueries({ queryKey: ["runs"] });
      qc.invalidateQueries({ queryKey: ["compute"] });
      navigate(`/runs/${encodeURIComponent(run.id)}`);
    },
  });

  if (reg.isError) return <Notice tone="bad">Couldn't load the registry: {(reg.error as Error).message}</Notice>;
  if (!registry || !form) return <Spinner />;

  const set = (patch: Partial<TrainForm>) => setForm((f) => (f ? { ...f, ...patch } : f));
  const setTask = (task: string) => set({ ...defaultsFor(registry, task) });
  const setModel = (id: string) => {
    const next = registry.models.find((m) => m.id === id);
    const keep = next?.plugin === model?.plugin ? form.values : {};
    set({ model: id, values: keep });
  };

  const datasets = (datasetsQ.data ?? registry.datasets).filter((d) => d.task === form.task);
  const trainedClasses = (() => {
    const all = Object.keys(datasets.find((d) => d.id === form.dataset)?.classes ?? {});
    return form.classes?.length ? form.classes : all;
  })();
  // Other datasets of the task that can be mixed in (COCO JSON, like extra_train needs).
  const otherDatasets = datasets.filter((d) => d.id !== form.dataset && d.format === "COCO JSON");
  const models = registry.models
    .filter((m) => m.task === form.task)
    .filter((m) => !form.startFrom || m.id === form.model) // the trained weights only fit their own model
    .filter((m) => licenseAllowed(m, licFilter) || m.id === form.model)
    .filter((m) => {
      const q = modelSearch.trim().toLowerCase();
      return !q || `${m.name} ${m.ref} ${m.license}`.toLowerCase().includes(q) || m.id === form.model;
    })
    .sort((a, b) => Number(b.source === "Recommended") - Number(a.source === "Recommended"));
  const compute = computeQ.data ?? [];
  const selectedCompute = compute.find((c) => c.id === form.compute);
  const dataset = datasets.find((d) => d.id === form.dataset);
  const basic = fields.filter((s) => !isAdvanced(s));
  const adv = fields.filter(isAdvanced);

  const problems: string[] = [];
  const checkError = check.error instanceof ApiError ? check.error : null;
  if (!pending && checkError) problems.push(...(checkError.problems.length ? checkError.problems : [checkError.message]));
  if (model && !canTrain(model, registry.plugins)) problems.push(`${plugin?.name ?? model.plugin} can't train yet in this version: pick a model that uses another plug-in.`);
  if (dataset && dataset.available === false) problems.push(`The files for "${dataset.name}" aren't on this machine${dataset.path ? ` (expected in ${dataset.path})` : ""}.`);
  const manual = Boolean(selectedCompute?.manual);
  if (selectedCompute && !selectedCompute.can_run_jobs && !manual) problems.push(selectedCompute.problem ?? `${selectedCompute.name} can't run jobs yet.`);
  const startError = (manual ? notebook.error : start.error) instanceof ApiError ? ((manual ? notebook.error : start.error) as ApiError) : null;

  const est = check.data?.estimate;
  const canStart = Boolean(config) && !pending && check.isSuccess && !check.isPlaceholderData && problems.length === 0;

  return (
    <>
      <PageHead
        title="Train"
        sub={
          fromRun && continuing ? (
            <>
              Improving the trained model of <b>{fromRun}</b>: same data and classes, a shorter and gentler training. Add new data below, then
              start.
            </>
          ) : fromRun ? (
            <>
              Settings copied from <b>{fromRun}</b>. Change anything, then start.
            </>
          ) : (
            "Pick what to train, where to train it, and how long. The estimate updates as you go."
          )
        }
      />

      <div className="grid items-start gap-4 lg:grid-cols-[minmax(0,1fr)_340px]">
        <div className="grid gap-4">
          {form.startFrom && (
            <Notice>
              <span>
                <TrendingUp className="mr-1 inline size-4" aria-hidden />
                <b>Starting from a trained model:</b> <code className="font-mono text-[13px]">{form.startFrom.split("/").pop()}</code>. Training
                continues from what it already learned. Keep its data in and add new data, so it doesn't forget.{" "}
                <button type="button" className="font-semibold underline" onClick={() => set({ startFrom: undefined })}>
                  Start from the original model instead
                </button>
              </span>
            </Notice>
          )}
          <Card title="1. Task and data">
            <div className="grid gap-4 sm:grid-cols-[minmax(0,240px)_1fr]">
              <div>
                <Label htmlFor="task">Task</Label>
                <select id="task" className={inputClass} value={form.task} onChange={(e) => setTask(e.target.value)}>
                  {registry.tasks.map((t) => (
                    <option key={t.id} value={t.id}>
                      {t.name}
                    </option>
                  ))}
                </select>
              </div>
              <div className="grid gap-2">
                <span className="text-sm text-mute">Dataset</span>
                {datasets.length === 0 && <Notice tone="warn">No dataset for this task in the registry yet.</Notice>}
                {datasets.map((d) => (
                  <ChoiceRow key={d.id} name="dataset" value={d.id} checked={form.dataset === d.id} onSelect={() => set({ dataset: d.id, extraTrain: [], classes: undefined })}>
                    <div className="flex flex-wrap items-center gap-2">
                      <b>{d.name}</b>
                      <LicenseBadge lic={d.lic} text={d.license} />
                      {d.available ? <Badge tone="ok">Files on this machine</Badge> : <Badge tone="warn">No files here</Badge>}
                    </div>
                    <div className="mt-1 text-sm text-mute">
                      {d.format}
                      {d.size ? ` · ${d.size.toLocaleString()} examples` : ""}
                      {d.classes ? ` · ${Object.keys(d.classes).length} classes` : ""}
                    </div>
                  </ChoiceRow>
                ))}
                {dataset?.classes && Object.keys(dataset.classes).length > 1 && form.task === "detection" && (
                  <fieldset className="rounded-lg border border-line p-3">
                    <legend className="px-1 text-sm text-mute">Classes to train</legend>
                    <div className="flex flex-wrap gap-x-5 gap-y-2">
                      {Object.keys(dataset.classes).map((c) => {
                        const all = Object.keys(dataset.classes!);
                        const chosen = form.classes?.length ? form.classes : all;
                        const on = chosen.includes(c);
                        return (
                          <label key={c} className="flex items-center gap-2 text-[15px]">
                            <input
                              type="checkbox"
                              className="size-4"
                              checked={on}
                              disabled={on && chosen.length === 1}
                              onChange={() => {
                                const next = on ? chosen.filter((x) => x !== c) : all.filter((x) => x === c || chosen.includes(x));
                                set({ classes: next.length === all.length ? undefined : next });
                              }}
                            />
                            {c}
                            {dataset.alert_classes?.includes(c) && <Badge tone="bad">alert</Badge>}
                          </label>
                        );
                      })}
                    </div>
                    {form.classes?.length ? (
                      <p className="mt-2 text-sm text-mute">
                        Boxes of the other classes are left out; their images stay as pictures with nothing to find, which teaches the model what
                        those scenes are <i>not</i>.
                      </p>
                    ) : null}
                  </fieldset>
                )}
                {dataset?.hard_negatives && (
                  <label className="flex items-start gap-2 rounded-lg border border-line p-3 text-[15px]">
                    <input
                      type="checkbox"
                      className="mt-1 size-4"
                      checked={Boolean(form.extraTrain?.some((x) => x.path === dataset.hard_negatives!.path))}
                      onChange={(e) => {
                        const hn = dataset.hard_negatives!;
                        set({
                          extraTrain: toggleExtra(form.extraTrain, { path: hn.path, name: hn.name, license: hn.license, lic: hn.lic }, e.target.checked),
                        });
                      }}
                    />
                    <span>
                      <b>Add {hn(dataset.hard_negatives.images)} from your false alarms</b> (hard negatives, from{" "}
                      {dataset.hard_negatives.alerts} alert{dataset.hard_negatives.alerts === 1 ? "" : "s"} marked on Try it). They teach the
                      model which scenes are <i>not</i> a detection.{" "}
                      <span className="text-mute">
                        Training images only, on This machine. License: <LicenseBadge lic={dataset.hard_negatives.lic} text={dataset.hard_negatives.license} />
                      </span>
                    </span>
                  </label>
                )}
                {dataset && form.task === "detection" && otherDatasets.length > 0 && (
                  <fieldset className="rounded-lg border border-line p-3">
                    <legend className="px-1 text-sm text-mute">Also train on</legend>
                    <div className="grid gap-2">
                      {otherDatasets.map((d) => {
                        const on = Boolean(form.extraTrain?.some((x) => x.path === d.path));
                        const theirs = Object.keys(d.classes ?? {});
                        const match = theirs.filter((c) => trainedClasses.includes(c));
                        const ignored = theirs.filter((c) => !trainedClasses.includes(c));
                        return (
                          <label key={d.id} className="flex items-start gap-2 text-[15px]">
                            <input
                              type="checkbox"
                              className="mt-1 size-4"
                              checked={on}
                              disabled={!d.available || !d.path}
                              onChange={(e) =>
                                set({ extraTrain: toggleExtra(form.extraTrain, { path: d.path!, name: d.name, license: d.license, lic: d.lic }, e.target.checked) })
                              }
                            />
                            <span className="grid gap-1">
                              <span className="flex flex-wrap items-center gap-2">
                                <b>{d.name}</b>
                                <LicenseBadge lic={d.lic} text={d.license} />
                                {!d.available && <Badge tone="warn">No files here</Badge>}
                                {d.format !== "COCO JSON" && <Badge tone="warn">{d.format}: not supported here</Badge>}
                              </span>
                              {theirs.length > 0 && match.length === 0 ? (
                                <span className="text-sm text-bad">
                                  None of its classes ({theirs.join(", ")}) match {trainedClasses.join(", ")}: its images would count as having
                                  nothing to find. Use the same class names.
                                </span>
                              ) : (
                                <span className="text-sm text-mute">
                                  {match.length ? `Adds its ${match.join(", ")} boxes` : "Adds its images"}
                                  {ignored.length ? `; ${ignored.join(", ")} boxes are left out` : ""}. Its training images only (validation and test
                                  stay {dataset.name}'s, so scores stay comparable).
                                </span>
                              )}
                            </span>
                          </label>
                        );
                      })}
                    </div>
                  </fieldset>
                )}
              </div>
            </div>
          </Card>

          <Card
            title="2. Model"
            action={
              <div className="flex flex-wrap gap-2">
                <div className="relative">
                  <Search className="pointer-events-none absolute top-3.5 left-3 size-4 text-mute" aria-hidden />
                  <input
                    aria-label="Search models"
                    placeholder="Search"
                    className={cn(inputClass, "w-48 pl-9")}
                    value={modelSearch}
                    onChange={(e) => setModelSearch(e.target.value)}
                  />
                </div>
                <select aria-label="License filter" className={cn(inputClass, "w-auto")} value={licFilter} onChange={(e) => setLicFilter(e.target.value as LicenseFilter)}>
                  {LICENSE_FILTERS.map((f) => (
                    <option key={f.id} value={f.id}>
                      {f.label}
                    </option>
                  ))}
                </select>
              </div>
            }
          >
            <div className="grid gap-2">
              {models.length === 0 && <p className="text-mute">No models match.</p>}
              {models.map((m) => {
                const trainable = canTrain(m, registry.plugins);
                const pl = registry.plugins.find((p) => p.id === m.plugin);
                return (
                  <ChoiceRow key={m.id} name="model" value={m.id} checked={form.model === m.id} onSelect={() => setModel(m.id)}>
                    <div className="flex flex-wrap items-center gap-2">
                      <b>{m.name}</b>
                      {m.source === "Recommended" && <Badge tone="info">Recommended</Badge>}
                      <LicenseBadge lic={m.lic} text={m.license} />
                      {!trainable && <Badge tone="unk">Can't train yet</Badge>}
                    </div>
                    <div className="mt-1 text-sm text-mute">
                      <code className="font-mono">{m.ref}</code> · {pl?.name ?? m.plugin}
                      {m.params ? ` · ${m.params}M parameters` : ""}
                      {m.pre ? ` · pretrained on ${m.pre}` : ""}
                    </div>
                  </ChoiceRow>
                );
              })}
            </div>
          </Card>

          <Card title="3. Where to train">
            <div className="grid gap-2 sm:grid-cols-2">
              {compute.length === 0 && <Spinner />}
              {compute.map((c) => (
                <ChoiceRow key={c.id} name="compute" value={c.id} checked={form.compute === c.id} disabled={!c.can_run_jobs && !c.manual} onSelect={() => set({ compute: c.id })}>
                  <div className="flex flex-wrap items-center gap-2">
                    <b>{c.name}</b>
                    {c.state === "busy" && <Badge tone="info">Busy{c.queued ? ` · ${c.queued} waiting` : ""}</Badge>}
                    {c.manual ? <Badge tone="info">You run it</Badge> : !c.can_run_jobs && <Badge tone="unk">Not connected yet</Badge>}
                  </div>
                  <div className="mt-1 text-sm text-mute">
                    {c.gpu}
                    {c.this_machine && c.hardware ? ` · ${c.hardware.ram_gb} GB RAM` : ""}
                    {c.cost ? ` · $${c.cost}/h` : ""}
                  </div>
                </ChoiceRow>
              ))}
            </div>
          </Card>

          <Card title="4. Settings">
            <div className="mb-4 flex flex-wrap gap-2" role="radiogroup" aria-label="Preset">
              {PRESETS.map((p) => (
                <button
                  key={p.id}
                  type="button"
                  role="radio"
                  aria-checked={form.preset === p.id}
                  onClick={() => set({ preset: p.id })}
                  className={cn(
                    "min-h-11 rounded-lg border px-4 py-1.5 text-left",
                    form.preset === p.id ? "border-acc bg-acc text-acc-ink" : "border-line hover:border-mute",
                  )}
                >
                  <b className="block">{p.label}</b>
                  <span className={cn("text-[13px]", form.preset === p.id ? "text-acc-ink/90" : "text-mute")}>{p.hint}</span>
                </button>
              ))}
            </div>

            <div className="grid grid-cols-[repeat(auto-fill,minmax(180px,1fr))] gap-x-4 gap-y-1">
              {basic.map((s) => (
                <SettingField
                  key={s.k}
                  s={s}
                  preset={form.preset}
                  values={form.values}
                  onChange={(v) => set({ values: { ...form.values, [s.k]: v } })}
                  onReset={() => {
                    const { [s.k]: _, ...rest } = form.values;
                    set({ values: rest });
                  }}
                />
              ))}
              <div>
                <Label htmlFor="subset">Use part of the training images</Label>
                <input
                  id="subset"
                  className={inputClass}
                  placeholder="All"
                  value={form.subset}
                  onChange={(e) => set({ subset: e.target.value })}
                />
                <p className="mt-1 text-[13px] text-mute">A count (300) or a share (25%). Test images stay whole.</p>
              </div>
            </div>

            {adv.length > 0 && (
              <>
                <button
                  type="button"
                  className="mt-3 inline-flex items-center gap-1 text-sm font-semibold"
                  aria-expanded={advanced}
                  onClick={() => setAdvanced((a) => !a)}
                >
                  <ChevronDown className={cn("size-4 transition-transform", advanced && "rotate-180")} aria-hidden />
                  {advanced ? "Hide" : "Show"} advanced settings ({adv.length})
                </button>
                {advanced && (
                  <div className="mt-3 grid grid-cols-[repeat(auto-fill,minmax(180px,1fr))] gap-x-4 gap-y-1">
                    {adv.map((s) => (
                      <SettingField
                        key={s.k}
                        s={s}
                        preset={form.preset}
                        values={form.values}
                        onChange={(v) => set({ values: { ...form.values, [s.k]: v } })}
                        onReset={() => {
                          const { [s.k]: _, ...rest } = form.values;
                          set({ values: rest });
                        }}
                      />
                    ))}
                  </div>
                )}
              </>
            )}

            <div className="mt-4 max-w-sm">
              <Label htmlFor="name">Run name (optional)</Label>
              <input id="name" className={inputClass} placeholder={`${form.model}-${form.dataset}`} value={form.name} onChange={(e) => set({ name: e.target.value })} />
            </div>
          </Card>
        </div>

        <aside className="grid gap-4 lg:sticky lg:top-4" aria-label="Summary">
          <Card title="Estimate">
            {!est && check.isFetching && <Spinner label="Checking" />}
            {est && (
              <div className={cn("grid gap-3 transition-opacity", (pending || check.isFetching) && "opacity-60")}>
                <div>
                  <div className="text-[28px] leading-tight font-extrabold">{est.time}</div>
                  <div className="text-sm text-mute">{est.basis}</div>
                </div>
                <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1.5 text-[15px]">
                  <dt className="text-mute">Images</dt>
                  <dd>{est.train_images?.toLocaleString() ?? "–"} per epoch · {est.epochs} epochs</dd>
                  <dt className="text-mute">Memory</dt>
                  <dd>
                    {est.memory.needed_gb != null ? `${est.memory.needed_gb} GB` : "–"}
                    {est.memory.available_gb != null ? ` of ${est.memory.available_gb} GB` : ""}{" "}
                    {est.memory.fits === true && <Check className="inline size-4 text-ok" aria-label="fits" />}
                    {est.memory.fits === false && <Badge tone="bad">won't fit</Badge>}
                    <div className="text-[13px] text-mute">{est.memory.where}</div>
                  </dd>
                  <dt className="text-mute">Cost</dt>
                  <dd>{est.cost_usd ? `about $${est.cost_usd.toFixed(2)}` : "Free"}</dd>
                  <dt className="text-mute">License</dt>
                  <dd>
                    <LicenseBadge lic={est.license.class} />
                    {est.license.export_needs_confirmation && <div className="mt-1 text-[13px] text-mute">Exporting will ask you to confirm.</div>}
                  </dd>
                </dl>
              </div>
            )}
            {!est && !check.isFetching && !configKey && <p className="text-mute">Pick a dataset and a model.</p>}
          </Card>

          {(check.data?.warnings.length ?? 0) > 0 && !checkError && (
            <Notice tone="warn">
              <ul className="list-disc pl-4">
                {check.data!.warnings.map((w) => (
                  <li key={w}>{w}</li>
                ))}
              </ul>
            </Notice>
          )}
          {problems.length > 0 && (
            <Notice tone="bad">
              <b>Can't start yet:</b>
              <ul className="list-disc pl-4">
                {problems.map((p) => (
                  <li key={p}>{p}</li>
                ))}
              </ul>
            </Notice>
          )}
          {startError && (
            <Notice tone="bad">
              <b>{startError.message}</b>
              {startError.problems.length > 0 && (
                <ul className="list-disc pl-4">
                  {startError.problems.map((p) => (
                    <li key={p}>{p}</li>
                  ))}
                </ul>
              )}
            </Notice>
          )}

          {manual ? (
            <>
              <Button variant="primary" className="w-full" disabled={!canStart} busy={notebook.isPending} onClick={() => notebook.mutate()}>
                Download Colab notebook
              </Button>
              <p className="text-[13px] text-mute">
                {notebook.isSuccess ? `Saved ${notebook.data}. ` : ""}
                Open it at colab.research.google.com (File, Upload notebook) and follow its first cell. When it's done it
                downloads the run as a .zip: bring it back with Runs, Import a run.
              </p>
            </>
          ) : (
            <Button variant="primary" className="w-full" disabled={!canStart} busy={start.isPending} onClick={() => start.mutate()}>
              Start training
            </Button>
          )}

          {check.data?.config_yaml && (
            <div>
              <button type="button" className="inline-flex items-center gap-1.5 text-sm font-semibold" aria-expanded={showYaml} onClick={() => setShowYaml((s) => !s)}>
                <Code2 className="size-4" aria-hidden /> {showYaml ? "Hide" : "View"} config
              </button>
              {showYaml && (
                <>
                  <pre className="mt-2 overflow-x-auto rounded-lg border border-line bg-panel p-3 font-mono text-[13px]">{check.data.config_yaml}</pre>
                  <p className="mt-1 text-[13px] text-mute">
                    Save it as a file to run the same training from a terminal: <code className="font-mono">uv run studio train config.yaml</code>
                  </p>
                </>
              )}
            </div>
          )}
        </aside>
      </div>
    </>
  );
}
