// One run: live progress, loss chart, log, Stop / Resume / Duplicate, and its test scores when finished.

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { ArrowLeft, BarChart3, Copy, PackageOpen, Play, Sparkles, Square, TrendingUp } from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { Link, useNavigate, useParams } from "react-router";
import LossChart from "@/components/LossChart";
import { Badge, Button, Card, LicenseBadge, Notice, PageHead, ProgressBar, Spinner, Stat, StatusBadge } from "@/components/ui";
import { api, ApiError } from "@/lib/api";
import { ACTIVE, duration, num, score, when } from "@/lib/format";
import { useRunLive } from "@/lib/live";
import { useRegistry } from "@/lib/queries";
import type { RunView } from "@/lib/types";

const PHASE: Record<string, string> = {
  preparing: "Getting ready: loading the data and the model",
  training: "Training",
  evaluating: "Scoring the model on the test images",
  done: "Done",
  stopped: "Stopped",
  failed: "Failed",
};

function LogView({ lines, empty }: { lines: string[]; empty: string }) {
  const box = useRef<HTMLPreElement>(null);
  const stick = useRef(true);
  useEffect(() => {
    const el = box.current;
    if (el && stick.current) el.scrollTop = el.scrollHeight;
  }, [lines]);
  return (
    <pre
      ref={box}
      onScroll={(e) => {
        const el = e.currentTarget;
        stick.current = el.scrollHeight - el.scrollTop - el.clientHeight < 40;
      }}
      className="h-72 overflow-auto rounded-lg bg-[#0d1c24] p-3 font-mono text-[12.5px] leading-relaxed whitespace-pre-wrap text-[#d8e6ec]"
      aria-label="Training log"
      tabIndex={0}
    >
      {lines.length ? lines.join("\n") : empty}
    </pre>
  );
}

function ProgressCard({ run }: { run: RunView }) {
  const p = run.progress;
  const active = ACTIVE.has(run.status);
  if (run.status === "queued") {
    return (
      <Card title="Progress">
        <p>Waiting for the compute to be free. It starts as soon as the current job ends.</p>
      </Card>
    );
  }
  if (!p) return null;
  return (
    <Card title="Progress">
      <div className="mb-2 flex flex-wrap items-baseline justify-between gap-2">
        <span className="font-semibold">
          {(p.phase && PHASE[p.phase]) ?? p.phase ?? ""}
          {p.message && <span className="ml-2 font-normal text-mute">{p.message}</span>}
        </span>
        <span className="text-sm text-mute">
          {p.step != null && p.total_steps ? `step ${p.step} of ${p.total_steps}` : ""}
          {p.epoch != null && p.epochs ? ` · epoch ${Math.min(Math.floor(p.epoch) + 1, Math.round(p.epochs))} of ${Math.round(p.epochs)}` : ""}
        </span>
      </div>
      <ProgressBar value={p.percent ?? (run.status === "finished" ? 100 : 0)} label="Training progress" />
      <div className="mt-2 flex flex-wrap gap-x-5 gap-y-1 text-sm text-mute">
        <span>{p.percent != null ? `${Math.round(p.percent)}%` : ""}</span>
        {active && p.eta_seconds != null && <span>about {duration(p.eta_seconds)} left</span>}
        {active && p.seconds_per_step != null && <span>{num(p.seconds_per_step, 1)} s per step</span>}
        {p.eval_loss != null && <span>last validation loss {num(p.eval_loss)}</span>}
      </div>
    </Card>
  );
}

function Scores({ run, metrics }: { run: RunView; metrics: string[] }) {
  const ev = run.evaluation?.metrics ?? run.eval;
  if (!ev) return null;
  const keys = [...metrics.filter((m) => m in ev), ...Object.keys(ev).filter((k) => !metrics.includes(k))];
  const perClass = run.evaluation?.per_class;
  const cols = perClass ? [...new Set(Object.values(perClass).flatMap((c) => Object.keys(c)))] : [];
  return (
    <Card title={`Scores on the ${run.eval_split ?? "test"} images`}>
      <div className="grid grid-cols-[repeat(auto-fit,minmax(150px,1fr))] gap-3">
        {keys.map((k) => (
          <Stat key={k} value={score(ev[k])} label={k} />
        ))}
      </div>
      {perClass && (
        <div className="mt-4 overflow-x-auto">
          <table className="w-full text-left text-[15px]">
            <thead className="text-sm text-mute">
              <tr>
                <th className="py-2 pr-4 font-semibold">Class</th>
                {cols.map((c) => (
                  <th key={c} className="py-2 pr-4 font-semibold">
                    {c}
                  </th>
                ))}
              </tr>
            </thead>
            <tbody>
              {Object.entries(perClass).map(([name, vals]) => (
                <tr key={name} className="border-t border-line">
                  <td className="py-2 pr-4 font-semibold">{name}</td>
                  {cols.map((c) => (
                    <td key={c} className="py-2 pr-4">
                      {c === "boxes" || c === "images" ? vals[c] : score(vals[c])}
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </Card>
  );
}

export default function RunDetail() {
  const { id = "" } = useParams();
  const navigate = useNavigate();
  const qc = useQueryClient();
  const reg = useRegistry();
  const run = useQuery({ queryKey: ["run", id], queryFn: () => api.run(id), refetchInterval: (q) => (q.state.data && ACTIVE.has(q.state.data.status) ? 5_000 : false) });
  const active = Boolean(run.data && ACTIVE.has(run.data.status));
  const live = useRunLive(id, active);
  const [confirmForce, setConfirmForce] = useState(false);

  const after = (r: RunView) => {
    qc.setQueryData<RunView>(["run", id], (old) => (old ? { ...old, ...r } : r));
    qc.invalidateQueries({ queryKey: ["run", id] });
    qc.invalidateQueries({ queryKey: ["runs"] });
    qc.invalidateQueries({ queryKey: ["compute"] });
  };
  const stop = useMutation({ mutationFn: (force: boolean) => api.stopRun(id, force), onSuccess: after });
  const resume = useMutation({ mutationFn: () => api.resumeRun(id), onSuccess: after });
  const actionError = [stop.error, resume.error].find((e) => e instanceof ApiError) as ApiError | undefined;

  if (run.isPending) return <Spinner />;
  if (run.isError) {
    return (
      <>
        <Link to="/runs" className="mb-3 inline-flex items-center gap-1 text-sm font-semibold">
          <ArrowLeft className="size-4" aria-hidden /> All runs
        </Link>
        <Notice tone="bad">{(run.error as Error).message}</Notice>
      </>
    );
  }
  const r = run.data;
  const task = reg.data?.tasks.find((t) => t.id === r.task);
  const modelName = r.model?.name ?? reg.data?.models.find((m) => m.id === r.model?.id)?.name ?? r.model?.id;
  const dataName = r.dataset?.name ?? reg.data?.datasets.find((d) => d.id === r.dataset?.id)?.name ?? r.dataset?.id;

  return (
    <>
      <Link to="/runs" className="mb-3 inline-flex items-center gap-1 text-sm font-semibold">
        <ArrowLeft className="size-4" aria-hidden /> All runs
      </Link>
      <PageHead
        title={r.name || r.id}
        sub={
          <span className="inline-flex flex-wrap items-center gap-2">
            <StatusBadge status={r.status} />
            <LicenseBadge lic={r.license_class} />
            <span className="font-mono text-[13px]">{r.id}</span>
          </span>
        }
        actions={
          <>
            {r.can_stop && r.status !== "stopping" && (
              <Button variant="danger" busy={stop.isPending} onClick={() => stop.mutate(false)}>
                <Square className="size-4" aria-hidden /> {r.status === "queued" ? "Cancel" : "Stop"}
              </Button>
            )}
            {r.status === "stopping" &&
              (confirmForce ? (
                <Button variant="danger" busy={stop.isPending} onClick={() => stop.mutate(true)}>
                  End it now (loses the current epoch)
                </Button>
              ) : (
                <Button onClick={() => setConfirmForce(true)}>Stopping… end it now?</Button>
              ))}
            {r.can_resume && (
              <Button variant="primary" busy={resume.isPending} onClick={() => resume.mutate()}>
                <Play className="size-4" aria-hidden /> Resume
              </Button>
            )}
            {r.status === "finished" && (
              <>
                <Button onClick={() => navigate(`/evaluate?run=${encodeURIComponent(r.id)}`)}>
                  <BarChart3 className="size-4" aria-hidden /> Evaluate
                </Button>
                {r.task === "detection" && (
                  <Button onClick={() => navigate(`/try?run=${encodeURIComponent(r.id)}`)}>
                    <Sparkles className="size-4" aria-hidden /> Try it
                  </Button>
                )}
                <Button onClick={() => navigate(`/export?run=${encodeURIComponent(r.id)}`)}>
                  <PackageOpen className="size-4" aria-hidden /> Export
                </Button>
                {r.task === "detection" && (
                  <Button
                    onClick={() => navigate(`/train?from=${encodeURIComponent(r.id)}&continue=1`)}
                    title="Start a new training from this run's trained model, e.g. with more data"
                  >
                    <TrendingUp className="size-4" aria-hidden /> Train more from this model
                  </Button>
                )}
              </>
            )}
            <Button onClick={() => navigate(`/train?from=${encodeURIComponent(r.id)}`)}>
              <Copy className="size-4" aria-hidden /> Duplicate
            </Button>
          </>
        }
      />

      <div className="grid gap-4">
        {r.note && <Notice tone="warn">{r.note}</Notice>}
        {r.error &&
          (r.status === "stopped" && r.can_resume ? (
            <Notice>
              {/* The runner's message ends with the terminal command; in the app, the button does it. */}
              {r.error.split(";")[0].replace(/^stopped/, "Stopped")}. Press <b>Resume</b> to continue from the last saved checkpoint.
            </Notice>
          ) : (
            <Notice tone={r.status === "stopped" ? "info" : "bad"}>
              <span className="whitespace-pre-wrap">{r.error}</span>
            </Notice>
          ))}
        {actionError && (
          <Notice tone="bad">
            {actionError.message}
            {actionError.problems.map((p) => (
              <div key={p}>{p}</div>
            ))}
          </Notice>
        )}

        <ProgressCard run={r} />
        <Scores run={r} metrics={task?.metrics ?? []} />

        <Card title="Loss" action={active && <Badge tone={live.connected ? "ok" : "unk"}>{live.connected ? "Live" : "Connecting…"}</Badge>}>
          <LossChart rows={live.rows} />
        </Card>

        <Card title="Log">
          <LogView
            lines={live.lines}
            empty={active ? "No log lines yet." : "This run has no log file. Runs started with `studio train` in a terminal print their log there."}
          />
        </Card>

        <Card title="Details">
          <dl className="grid gap-x-6 gap-y-2 text-[15px] sm:grid-cols-[auto_1fr]">
            <dt className="text-mute">Model</dt>
            <dd>
              {modelName ?? "–"} <code className="font-mono text-[13px] text-mute">{r.model?.ref}</code>
              {r.model?.license && <span className="text-mute"> · {r.model.license}</span>}
            </dd>
            <dt className="text-mute">Data</dt>
            <dd>
              {dataName ?? "–"}
              {r.dataset?.license && <span className="text-mute"> · {r.dataset.license}</span>}
              {r.subset != null && <span className="text-mute"> · subset {r.subset}</span>}
            </dd>
            <dt className="text-mute">Compute</dt>
            <dd>
              {r.compute ?? "–"}
              {r.device && <span className="text-mute"> · {r.device.type.toUpperCase()} ({r.device.name})</span>}
            </dd>
            <dt className="text-mute">Time</dt>
            <dd>
              started {when(r.started ?? r.created)}
              {r.finished && ` · ended ${when(r.finished)}`}
              {r.seconds ? ` · took ${duration(r.seconds)}` : ""}
            </dd>
            <dt className="text-mute">Preset</dt>
            <dd>{r.preset ?? "–"}</dd>
            {r.settings && (
              <>
                <dt className="text-mute">Settings</dt>
                <dd className="font-mono text-[13px]">
                  {Object.entries(r.settings)
                    .map(([k, v]) => `${k}=${String(v)}`)
                    .join("  ")}
                </dd>
              </>
            )}
            <dt className="text-mute">Folder</dt>
            <dd className="font-mono text-[13px] break-all">{r.folder}</dd>
          </dl>
          {r.config_yaml && (
            <details className="mt-3">
              <summary className="cursor-pointer text-sm font-semibold">Run config</summary>
              <pre className="mt-2 overflow-x-auto rounded-lg border border-line p-3 font-mono text-[13px]">{r.config_yaml}</pre>
            </details>
          )}
        </Card>
      </div>
    </>
  );
}
