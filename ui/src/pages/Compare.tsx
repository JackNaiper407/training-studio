// Compare: tick up to four runs; their scores side by side, and the settings that differ highlighted.

import { useQuery } from "@tanstack/react-query";
import { useState } from "react";
import { useSearchParams } from "react-router";
import { GroupedBars, SERIES } from "@/components/viz";
import { Badge, Card, cn, LicenseBadge, Notice, PageHead, Spinner } from "@/components/ui";
import { api } from "@/lib/api";
import { duration, score, when } from "@/lib/format";
import { useProject, useRegistry, useRuns } from "@/lib/queries";
import type { CompareResult } from "@/lib/types";

export const MAX_RUNS = 4; // the chart's validated colours; more would need a fifth hue

type Row = { key: string; label: string; values: string[] };

export function compareRows(c: CompareResult, modelName: (id?: string) => string | undefined): Row[] {
  const runs = c.runs;
  const rows: Row[] = [
    { key: "model", label: "Model", values: runs.map((r) => modelName(r.model?.id) ?? r.model?.name ?? r.model?.ref ?? "–") },
    { key: "dataset", label: "Data", values: runs.map((r) => r.dataset?.name ?? r.dataset?.id ?? r.dataset?.path ?? "–") },
    { key: "preset", label: "Preset", values: runs.map((r) => r.preset ?? "–") },
    { key: "subset", label: "Subset", values: runs.map((r) => (r.subset == null ? "all images" : String(r.subset))) },
    { key: "classes", label: "Classes", values: runs.map((r) => (r.classes?.length ? r.classes.join(", ") : "all")) },
    {
      key: "extra_train",
      label: "Extra training images",
      values: runs.map((r) => (r.extra_train?.length ? r.extra_train.map((x) => x.name ?? x.path).join(", ") : "none")),
    },
    { key: "start_from", label: "Started from", values: runs.map((r) => (r.start_from ? r.start_from.split("/").pop()! : "the original model")) },
  ];
  const keys = [...new Set(runs.flatMap((r) => Object.keys(r.settings ?? {})))].sort();
  for (const k of keys) rows.push({ key: k, label: k, values: runs.map((r) => (r.settings && k in r.settings ? String(r.settings[k]) : "–")) });
  return rows;
}

export default function Compare() {
  const runs = useRuns();
  const reg = useRegistry();
  const { project } = useProject();
  const [params, setParams] = useSearchParams();
  const [allSettings, setAllSettings] = useState(false);
  const scored = (runs.data ?? []).filter((r) => r.eval);
  const ordered = project ? [...scored.filter((r) => r.task === project.task), ...scored.filter((r) => r.task !== project.task)] : scored;
  const fromUrl = params.get("ids")?.split(",").filter(Boolean);
  const ids = fromUrl ?? ordered.slice(0, 2).map((r) => r.id);
  const setIds = (next: string[]) => setParams({ ids: next.join(",") });
  const cmp = useQuery({ queryKey: ["compare", ids], queryFn: () => api.compare(ids), enabled: ids.length >= 2 });
  const modelName = (id?: string) => reg.data?.models.find((m) => m.id === id)?.name;
  const c = cmp.data;
  const rows = c ? compareRows(c, modelName) : [];
  const shownRows = rows.filter((r) => allSettings || c?.differs.includes(r.key));

  return (
    <>
      <PageHead title="Compare" sub={`Tick two to ${MAX_RUNS} runs with scores. The settings that differ between them are highlighted.`} />
      {runs.isPending && <Spinner />}
      {runs.data && scored.length < 2 && <Notice>Comparing needs at least two runs with scores. Train another one first.</Notice>}
      {scored.length >= 2 && (
        <div className="grid gap-4 lg:grid-cols-[300px_minmax(0,1fr)]">
          <Card title="Runs">
            <ul className="grid gap-1.5">
              {ordered.map((r) => {
                const i = ids.indexOf(r.id);
                const on = i >= 0;
                const full = !on && ids.length >= MAX_RUNS;
                return (
                  <li key={r.id}>
                    <label className={cn("flex min-h-11 cursor-pointer items-start gap-3 rounded-lg border border-line p-2.5", full && "cursor-not-allowed opacity-50")}>
                      <input
                        type="checkbox"
                        className="mt-1 size-5 accent-acc"
                        checked={on}
                        disabled={full}
                        onChange={() => setIds(on ? ids.filter((x) => x !== r.id) : [...ids, r.id])}
                      />
                      <span className="min-w-0">
                        <span className="flex items-center gap-2 font-semibold">
                          {on && <span className="inline-block size-3 shrink-0 rounded-sm" style={{ background: SERIES[i] }} aria-hidden />}
                          <span className="truncate">{r.name}</span>
                        </span>
                        <span className="block text-[13px] text-mute">{when(r.finished ?? r.started)}</span>
                      </span>
                    </label>
                  </li>
                );
              })}
            </ul>
          </Card>

          <div className="grid min-w-0 content-start gap-4">
            {ids.length < 2 && <Notice>Tick at least two runs.</Notice>}
            {cmp.isPending && ids.length >= 2 && <Spinner />}
            {cmp.isError && <Notice tone="bad">{(cmp.error as Error).message}</Notice>}
            {c && (
              <>
                {c.note && <Notice tone="warn">{c.note}</Notice>}
                <Card title="Scores">
                  <GroupedBars
                    series={c.runs.map((r) => r.name)}
                    groups={c.metrics.map((m) => ({ key: m, values: c.runs.map((r) => r.eval?.[m] ?? null) }))}
                    format={score}
                  />
                </Card>
                <Card
                  title="What's different"
                  action={
                    <label className="flex items-center gap-2 text-sm">
                      <input type="checkbox" className="size-4 accent-acc" checked={allSettings} onChange={(e) => setAllSettings(e.target.checked)} />
                      Show every setting
                    </label>
                  }
                >
                  <div className="overflow-x-auto">
                    <table className="w-full text-left text-[15px]">
                      <thead className="text-sm">
                        <tr>
                          <th className="py-2 pr-4 font-semibold text-mute">Setting</th>
                          {c.runs.map((r, i) => (
                            <th key={r.id} className="py-2 pr-4 font-semibold">
                              <span className="mr-1.5 inline-block size-3 rounded-sm align-middle" style={{ background: SERIES[i] }} aria-hidden />
                              {r.name}
                            </th>
                          ))}
                        </tr>
                      </thead>
                      <tbody>
                        {c.metrics.map((m) => (
                          <tr key={m} className="border-t border-line">
                            <td className="py-2 pr-4 text-mute">{m}</td>
                            {c.runs.map((r) => {
                              const v = r.eval?.[m];
                              const best = v != null && v === Math.max(...c.runs.map((x) => x.eval?.[m] ?? -Infinity));
                              return (
                                <td key={r.id} className={cn("py-2 pr-4 tabular-nums", best && "font-bold")}>
                                  {score(v)}
                                  {best && <span className="sr-only"> (best)</span>}
                                </td>
                              );
                            })}
                          </tr>
                        ))}
                        {shownRows.map((row) => {
                          const differs = c.differs.includes(row.key);
                          return (
                            <tr key={row.key} className={cn("border-t border-line", differs && "bg-warn-bg")}>
                              <td className="py-2 pr-4">
                                {row.label} {differs && <Badge tone="warn">differs</Badge>}
                              </td>
                              {row.values.map((v, i) => (
                                <td key={c.runs[i].id} className="py-2 pr-4 font-mono text-[13px]">
                                  {v}
                                </td>
                              ))}
                            </tr>
                          );
                        })}
                        <tr className="border-t border-line">
                          <td className="py-2 pr-4 text-mute">Training time</td>
                          {c.runs.map((r) => (
                            <td key={r.id} className="py-2 pr-4">
                              {duration(r.seconds)}
                            </td>
                          ))}
                        </tr>
                        <tr className="border-t border-line">
                          <td className="py-2 pr-4 text-mute">License</td>
                          {c.runs.map((r) => (
                            <td key={r.id} className="py-2 pr-4">
                              <LicenseBadge lic={r.license_class} />
                            </td>
                          ))}
                        </tr>
                      </tbody>
                    </table>
                  </div>
                  {!allSettings && shownRows.length === 0 && <p className="mt-2 text-sm text-mute">These runs used the same model, data and settings.</p>}
                </Card>
              </>
            )}
          </div>
        </div>
      )}
    </>
  );
}
