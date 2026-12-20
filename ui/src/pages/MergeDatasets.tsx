// Merge datasets (Data screen): build a new dataset from others, with each source's classes mapped onto the new
// dataset's classes. The backend previews the result as you go and builds it into data/<id> (studio.data.builder).

import { keepPreviousData, useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Combine, Plus, Trash2 } from "lucide-react";
import { useEffect, useMemo, useState } from "react";
import { Badge, Button, Card, cn, inputClass, Label, LicenseBadge, Notice, Spinner } from "@/components/ui";
import { api } from "@/lib/api";
import { useDatasets } from "@/lib/queries";
import type { MergePreview, MergeRecipe, MergeSource } from "@/lib/types";
import { Problems } from "./Data";

const ID_RE = /^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$/;
export const TARGET_LABEL: Record<string, string> = { remove: "Remove boxes, keep image", skip: "Skip these images" };

/** "cigarette, smoking" -> ["cigarette", "smoking"] (trimmed, no empties, no repeats). */
export function parseClasses(text: string): string[] {
  return [...new Set(text.split(",").map((c) => c.trim()).filter(Boolean))];
}

/** The recipe to build: every source's mapping filled in from the preview's suggestions, so what was built is
 *  written down exactly (recipe.json) and a rebuild gives the same dataset. */
export function explicitRecipe(recipe: MergeRecipe, preview: MergePreview | undefined): MergeRecipe {
  return {
    ...recipe,
    sources: recipe.sources.map((s, i) => ({ ...s, mapping: { ...(preview?.sources[i]?.mapping ?? {}), ...s.mapping } })),
  };
}

function useDebounced<T>(value: T, ms: number): T {
  const [v, setV] = useState(value);
  useEffect(() => {
    const t = setTimeout(() => setV(value), ms);
    return () => clearTimeout(t);
  }, [value, ms]);
  return v;
}

export default function MergeDatasets({ initial, onBuilt }: { initial?: MergeRecipe; onBuilt: (id: string) => void }) {
  const qc = useQueryClient();
  const datasets = useDatasets();
  const [id, setId] = useState(initial?.id ?? "");
  const [name, setName] = useState(initial?.name ?? "");
  const [classesText, setClassesText] = useState(initial?.classes.join(", ") ?? "");
  const [sources, setSources] = useState<MergeSource[]>(initial?.sources ?? []);
  const [pick, setPick] = useState("");

  // What can be merged: COCO JSON detection datasets with files here, and their hard negatives.
  const options = useMemo(() => {
    const out: { key: string; label: string; source: MergeSource }[] = [];
    for (const d of datasets.data ?? []) {
      if (d.task !== "detection" || d.format !== "COCO JSON" || !d.available) continue;
      out.push({ key: `d:${d.id}`, label: d.name, source: { dataset: d.id, mapping: {} } });
      if (d.hard_negatives) {
        out.push({ key: `p:${d.hard_negatives.path}`, label: `${d.hard_negatives.name} (${d.hard_negatives.images} frames)`, source: { path: d.hard_negatives.path, mapping: {} } });
      }
    }
    return out;
  }, [datasets.data]);
  const keyOf = (s: MergeSource) => (s.dataset ? `d:${s.dataset}` : `p:${s.path}`);
  const unused = options.filter((o) => !sources.some((s) => keyOf(s) === o.key));

  const classes = parseClasses(classesText);
  const recipe: MergeRecipe = { id: id.trim(), name: name.trim() || id.trim(), classes, sources, split: "keep" };
  const ready = ID_RE.test(recipe.id) && classes.length > 0 && sources.length > 0;
  const key = useDebounced(ready ? JSON.stringify(recipe) : "", 300);
  const preview = useQuery({
    queryKey: ["merge-preview", key],
    queryFn: () => api.mergePreview(JSON.parse(key) as MergeRecipe),
    enabled: Boolean(key),
    placeholderData: keepPreviousData,
    retry: false,
  });
  const p = key ? preview.data : undefined;
  const build = useMutation({
    mutationFn: () => api.merge(explicitRecipe(recipe, p)),
    onSuccess: (r) => {
      qc.invalidateQueries({ queryKey: ["registry"] });
      qc.invalidateQueries({ queryKey: ["datasets"] });
      qc.invalidateQueries({ queryKey: ["check", r.id] });
      onBuilt(r.id);
    },
  });
  const setMapping = (i: number, cls: string, target: string) =>
    setSources(sources.map((s, j) => (j === i ? { ...s, mapping: { ...s.mapping, [cls]: target } } : s)));
  const splitNames = Object.keys(p?.splits ?? {});

  return (
    <Card title={initial ? `Rebuild ${initial.name}` : "Merge datasets into a new one"}>
      <p className="mb-3 text-[15px] text-mute">
        Combine datasets and choose what each of their classes becomes. Each source keeps its own train / validation / test split, so test
        images are never trained on. The result is a normal dataset in <code className="font-mono">data/&lt;id&gt;</code> you can train on,
        rebuild later and download.
      </p>
      <div className="grid gap-3 sm:grid-cols-3">
        <div>
          <Label htmlFor="mg-id">Id (letters, numbers, - and _)</Label>
          <input id="mg-id" className={inputClass} value={id} onChange={(e) => setId(e.target.value)} placeholder="smoking-v2" disabled={Boolean(initial)} />
          {id && !ID_RE.test(id.trim()) && <p className="mt-1 text-sm text-bad">Use letters, numbers, - and _ (start with a letter or number).</p>}
        </div>
        <div>
          <Label htmlFor="mg-name">Name</Label>
          <input id="mg-name" className={inputClass} value={name} onChange={(e) => setName(e.target.value)} placeholder="Smoking v2" />
        </div>
        <div>
          <Label htmlFor="mg-classes">Its classes (comma-separated)</Label>
          <input id="mg-classes" className={inputClass} value={classesText} onChange={(e) => setClassesText(e.target.value)} placeholder="cigarette, smoking" />
        </div>
      </div>

      <div className="mt-4 grid gap-3">
        <h3 className="font-semibold">Sources</h3>
        {sources.length === 0 && <p className="text-sm text-mute">Add the datasets to merge.</p>}
        {sources.map((s, i) => {
          const ps = p?.sources[i];
          const label = ps?.label ?? options.find((o) => o.key === keyOf(s))?.label ?? s.dataset ?? s.path;
          return (
            <div key={keyOf(s)} className="rounded-lg border border-line p-3">
              <div className="mb-2 flex flex-wrap items-center gap-2">
                <b>{label}</b>
                {ps && <LicenseBadge lic={ps.lic} text={ps.license} />}
                {ps && (
                  <span className="text-sm text-mute">
                    {Object.entries(ps.splits)
                      .map(([sp, n]) => `${sp} ${n}${ps.goes_to[sp] !== sp ? ` → ${ps.goes_to[sp]}` : ""}`)
                      .join(" · ")}
                  </span>
                )}
                <button type="button" className="ml-auto inline-flex items-center gap-1 text-sm font-semibold underline" onClick={() => setSources(sources.filter((_, j) => j !== i))}>
                  <Trash2 className="size-3.5" aria-hidden /> Remove
                </button>
              </div>
              {ps && Object.keys(ps.classes).length === 0 && <p className="text-sm text-mute">No boxes: every image is a picture with nothing to find (hard negatives).</p>}
              {ps && Object.keys(ps.classes).length > 0 && (
                <table className="w-full max-w-2xl text-left text-[15px]">
                  <thead className="text-sm text-mute">
                    <tr>
                      <th className="py-1 pr-4 font-semibold">Its class</th>
                      <th className="py-1 pr-4 font-semibold">Boxes</th>
                      <th className="py-1 font-semibold">Becomes</th>
                    </tr>
                  </thead>
                  <tbody>
                    {Object.entries(ps.classes).map(([cls, n]) => {
                      const value = s.mapping[cls] ?? ps.mapping[cls];
                      return (
                        <tr key={cls} className="border-t border-line">
                          <td className="py-1 pr-4 font-semibold">{cls}</td>
                          <td className="py-1 pr-4 tabular-nums">{n}</td>
                          <td className="py-1">
                            <span className="flex items-center gap-2">
                              <select
                                aria-label={`${label}: ${cls} becomes`}
                                className={cn(inputClass, "w-auto min-w-56")}
                                value={value}
                                onChange={(e) => setMapping(i, cls, e.target.value)}
                              >
                                {classes.map((c) => (
                                  <option key={c} value={c}>
                                    {c}
                                  </option>
                                ))}
                                <option value="remove">{TARGET_LABEL.remove}</option>
                                <option value="skip">{TARGET_LABEL.skip}</option>
                              </select>
                              {!(cls in s.mapping) && ps.suggested.includes(cls) && <Badge tone="info">suggested</Badge>}
                            </span>
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              )}
            </div>
          );
        })}
        {unused.length > 0 && (
          <div className="flex flex-wrap items-end gap-2">
            <div>
              <Label htmlFor="mg-add">Add a source</Label>
              <select id="mg-add" className={cn(inputClass, "w-auto min-w-72")} value={pick} onChange={(e) => setPick(e.target.value)}>
                <option value="">Choose a dataset…</option>
                {unused.map((o) => (
                  <option key={o.key} value={o.key}>
                    {o.label}
                  </option>
                ))}
              </select>
            </div>
            <Button
              disabled={!pick}
              onClick={() => {
                const o = options.find((x) => x.key === pick);
                if (o) setSources([...sources, o.source]);
                setPick("");
              }}
            >
              <Plus className="size-4" aria-hidden /> Add
            </Button>
          </div>
        )}
        <p className="text-sm text-mute">
          <b>Remove boxes, keep image</b>: for classes that truly aren't a detection (e.g. not_smoking, person); the image teaches what isn't one.{" "}
          <b>Skip these images</b>: for things that might look like one (e.g. vape), so they don't teach the wrong thing.
        </p>
      </div>

      <div className="mt-4 grid gap-3">
        {preview.isFetching && <Spinner label="Counting" />}
        <Problems error={key ? preview.error : null} />
        {p && (
          <>
            <h3 className="font-semibold">The new dataset</h3>
            <table className="w-full max-w-3xl text-left text-[15px]">
              <thead className="text-sm text-mute">
                <tr>
                  <th className="py-1 pr-4 font-semibold">Split</th>
                  <th className="py-1 pr-4 font-semibold">Images</th>
                  {p.classes.map((c) => (
                    <th key={c} className="py-1 pr-4 font-semibold">
                      {c} boxes
                    </th>
                  ))}
                  <th className="py-1 pr-4 font-semibold">Nothing to find</th>
                  <th className="py-1 font-semibold">Skipped</th>
                </tr>
              </thead>
              <tbody>
                {splitNames.map((sp) => (
                  <tr key={sp} className="border-t border-line tabular-nums">
                    <td className="py-1 pr-4 font-semibold">{sp}</td>
                    <td className="py-1 pr-4">{p.splits[sp].images}</td>
                    {p.classes.map((c) => (
                      <td key={c} className="py-1 pr-4">
                        {p.splits[sp].boxes[c] ?? 0}
                      </td>
                    ))}
                    <td className="py-1 pr-4">{p.splits[sp].empty}</td>
                    <td className="py-1">{p.splits[sp].skipped}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <div className="flex flex-wrap items-center gap-2 text-sm">
              License: <LicenseBadge lic={p.lic} text={p.license} />
            </div>
            {p.warnings.map((w) => (
              <Notice key={w} tone="warn">
                {w}
              </Notice>
            ))}
            {p.problems.length > 0 && (
              <Notice tone="bad">
                {p.problems.map((x) => (
                  <div key={x}>{x}</div>
                ))}
              </Notice>
            )}
          </>
        )}
        <Problems error={build.error} />
        <div>
          <Button variant="primary" disabled={!p || p.problems.length > 0 || preview.isFetching} busy={build.isPending} onClick={() => build.mutate()}>
            <Combine className="size-4" aria-hidden /> {p?.rebuild ? "Rebuild the dataset" : "Create the dataset"}
          </Button>
        </div>
      </div>
    </Card>
  );
}
