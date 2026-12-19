// Pick a finished run for the Evaluate, Try it and Export screens. The choice lives in the URL (?run=...),
// so links from a run's page open the right one and reloading keeps it.

import { useEffect } from "react";
import { useSearchParams } from "react-router";
import { when } from "@/lib/format";
import { useProject, useRuns } from "@/lib/queries";
import type { RunView } from "@/lib/types";
import { cn, inputClass, Label, Notice, Spinner } from "./ui";

/** Finished runs, the current project's task first. */
export function useFinishedRuns() {
  const runs = useRuns();
  const { project } = useProject();
  const done = (runs.data ?? []).filter((r) => r.status === "finished");
  const sorted = project ? [...done.filter((r) => r.task === project.task), ...done.filter((r) => r.task !== project.task)] : done;
  return { ...runs, finished: sorted };
}

export function useSelectedRun(): [RunView | undefined, (id: string) => void, ReturnType<typeof useFinishedRuns>] {
  const all = useFinishedRuns();
  const [params, setParams] = useSearchParams();
  const wanted = params.get("run");
  const run = all.finished.find((r) => r.id === wanted) ?? (wanted ? undefined : all.finished[0]);
  useEffect(() => {
    if (!wanted && run) setParams((p) => ({ ...Object.fromEntries(p), run: run.id }), { replace: true });
  }, [wanted, run, setParams]);
  const choose = (id: string) => setParams((p) => ({ ...Object.fromEntries(p), run: id }));
  return [run, choose, all];
}

export function RunPicker({ className, filter }: { className?: string; filter?: (r: RunView) => boolean }) {
  const [run, choose, all] = useSelectedRun();
  if (all.isPending) return <Spinner />;
  const options = filter ? all.finished.filter(filter) : all.finished;
  if (!options.length) return <Notice>No finished runs yet. Train a model first, then come back here.</Notice>;
  return (
    <div className={cn("max-w-xl", className)}>
      <Label htmlFor="run-pick">Run</Label>
      <select id="run-pick" className={inputClass} value={run?.id ?? ""} onChange={(e) => choose(e.target.value)}>
        {!run && <option value="">Pick a run…</option>}
        {options.map((r) => (
          <option key={r.id} value={r.id}>
            {r.name} · {when(r.finished ?? r.started)}
            {r.eval ? ` · ${Object.entries(r.eval)[0][0]} ${Object.entries(r.eval)[0][1]?.toFixed(3)}` : ""}
          </option>
        ))}
      </select>
    </div>
  );
}
