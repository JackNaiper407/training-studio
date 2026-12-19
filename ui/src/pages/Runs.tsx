// Runs: every run, from the app or the command line, newest first.

import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Plus, Upload } from "lucide-react";
import { useRef } from "react";
import { Link, useNavigate } from "react-router";
import { Button, LicenseBadge, Notice, PageHead, ProgressBar, Spinner, StatusBadge } from "@/components/ui";
import { api } from "@/lib/api";
import { duration, score, when } from "@/lib/format";
import { useRegistry, useRuns } from "@/lib/queries";
import type { RunView } from "@/lib/types";

function mainScore(run: RunView, metrics: string[] | undefined) {
  if (!run.eval) return null;
  const key = metrics?.find((m) => m in run.eval!) ?? Object.keys(run.eval)[0];
  return key ? { key, value: run.eval[key] } : null;
}

export default function Runs() {
  const runs = useRuns();
  const reg = useRegistry();
  const navigate = useNavigate();
  const qc = useQueryClient();
  const fileInput = useRef<HTMLInputElement>(null);
  const importRun = useMutation({
    mutationFn: (file: File) => api.importRun(file),
    onSuccess: (run) => {
      qc.invalidateQueries({ queryKey: ["runs"] });
      navigate(`/runs/${encodeURIComponent(run.id)}`);
    },
  });

  return (
    <>
      <PageHead
        title="Runs"
        sub="Runs started here or with `studio train` from a terminal. Click a run for live progress, logs and scores."
        actions={
          <>
            <input
              ref={fileInput}
              type="file"
              accept=".zip"
              className="hidden"
              aria-label="Run archive (.zip)"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) importRun.mutate(file);
                e.target.value = "";
              }}
            />
            <Button busy={importRun.isPending} onClick={() => fileInput.current?.click()} title="Add a run trained elsewhere, e.g. the .zip a Colab notebook downloaded">
              <Upload className="size-4" aria-hidden /> Import a run
            </Button>
            <Button variant="primary" onClick={() => navigate("/train")}>
              <Plus className="size-4" aria-hidden /> New run
            </Button>
          </>
        }
      />
      {importRun.isError && <Notice tone="bad">Couldn't import: {(importRun.error as Error).message}</Notice>}
      {runs.isPending && <Spinner />}
      {runs.isError && <Notice tone="bad">{(runs.error as Error).message}</Notice>}
      {runs.data?.length === 0 && <Notice>No runs yet. Start one from the Train screen.</Notice>}
      {runs.data && runs.data.length > 0 && (
        <div className="overflow-x-auto rounded-xl border border-line bg-panel">
          <table className="w-full text-left text-[15px]">
            <thead className="border-b border-line text-sm text-mute">
              <tr>
                <th className="px-4 py-3 font-semibold">Run</th>
                <th className="px-4 py-3 font-semibold">Status</th>
                <th className="px-4 py-3 font-semibold">Score</th>
                <th className="px-4 py-3 font-semibold">Model · data</th>
                <th className="px-4 py-3 font-semibold">License</th>
                <th className="px-4 py-3 font-semibold">Started</th>
              </tr>
            </thead>
            <tbody>
              {runs.data.map((r) => {
                const task = reg.data?.tasks.find((t) => t.id === r.task);
                const s = mainScore(r, task?.metrics);
                const active = r.status === "running" || r.status === "stopping";
                return (
                  <tr key={r.id} className="border-b border-line last:border-0 hover:bg-bg">
                    <td className="px-4 py-3">
                      <Link to={`/runs/${encodeURIComponent(r.id)}`} className="font-semibold hover:underline">
                        {r.name || r.id}
                      </Link>
                      <div className="font-mono text-[12px] text-mute">{r.id}</div>
                    </td>
                    <td className="min-w-40 px-4 py-3">
                      <StatusBadge status={r.status} />
                      {active && r.progress?.percent != null && (
                        <div className="mt-1.5">
                          <ProgressBar value={r.progress.percent} label={`${r.id} progress`} />
                          <div className="mt-0.5 text-[12px] text-mute">
                            {Math.round(r.progress.percent)}%
                            {r.progress.eta_seconds ? ` · ${duration(r.progress.eta_seconds)} left` : ""}
                          </div>
                        </div>
                      )}
                      {r.note && <div className="mt-1 text-[12px] text-mute">{r.note}</div>}
                    </td>
                    <td className="px-4 py-3">
                      {s ? (
                        <>
                          <b>{score(s.value)}</b> <span className="text-sm text-mute">{s.key}</span>
                        </>
                      ) : (
                        <span className="text-mute">–</span>
                      )}
                    </td>
                    <td className="px-4 py-3 text-sm">
                      <div>{r.model?.name ?? reg.data?.models.find((m) => m.id === r.model?.id)?.name ?? r.model?.id ?? r.model?.ref ?? "–"}</div>
                      <div className="text-mute">
                        {r.dataset?.name ?? reg.data?.datasets.find((d) => d.id === r.dataset?.id)?.name ?? r.dataset?.id ?? "–"}
                      </div>
                    </td>
                    <td className="px-4 py-3">
                      <LicenseBadge lic={r.license_class} />
                    </td>
                    <td className="px-4 py-3 text-sm whitespace-nowrap">
                      {when(r.started ?? r.created)}
                      {r.seconds ? <div className="text-mute">took {duration(r.seconds)}</div> : null}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      )}
    </>
  );
}
