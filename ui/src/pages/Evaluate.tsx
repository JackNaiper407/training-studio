// Evaluate: a finished run's test scores, per class, the confusion matrix and a gallery of its mistakes.
// Scores always come from the held-out test split (CLAUDE.md §5).

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Search } from "lucide-react";
import { useMemo, useState } from "react";
import { Link } from "react-router";
import { RunPicker, useSelectedRun } from "@/components/RunPicker";
import { BoxImage, ConfusionMatrix, HBars, OutcomeLegend } from "@/components/viz";
import { Button, Card, inputClass, Label, Notice, PageHead, Spinner, Stat } from "@/components/ui";
import { api, ApiError, urls } from "@/lib/api";
import { ACTIVE, score, when } from "@/lib/format";
import { useRegistry } from "@/lib/queries";
import type { Analysis, AnalysisImage, ClassAnalysis, ClassAnalysisImage, RunView } from "@/lib/types";

const FILTERS = {
  mistakes: { label: "All mistakes", test: (i: AnalysisImage) => i.mistakes > 0 },
  missed: { label: "Missed something", test: (i: AnalysisImage) => i.missed > 0 },
  false_alarm: { label: "False alarms", test: (i: AnalysisImage) => i.false_alarm > 0 },
  wrong_class: { label: "Wrong class", test: (i: AnalysisImage) => i.wrong_class > 0 },
  right: { label: "All right", test: (i: AnalysisImage) => i.mistakes === 0 },
};

function PerClass({ run }: { run: RunView }) {
  const pc = run.evaluation?.per_class;
  if (!pc) return null;
  const rows = (k: string) => Object.entries(pc).map(([name, v]) => ({ key: name, label: name, value: v[k] ?? null }));
  const boxes = Object.values(pc).some((v) => "boxes" in v);
  return (
    <Card title="Per class">
      <div className="grid gap-6 md:grid-cols-2">
        <div>
          <h3 className="mb-1 font-semibold">Recall: share of the real ones it finds</h3>
          <HBars label="Recall per class" rows={rows("Recall")} max={1} format={score} />
        </div>
        <div>
          <h3 className="mb-1 font-semibold">Precision: how often it's right when it says so</h3>
          <HBars label="Precision per class" rows={rows("Precision")} max={1} format={score} />
        </div>
      </div>
      {boxes ? (
        <p className="mt-3 text-sm text-mute">
          At score ≥ {run.evaluation && "conf_threshold" in run.evaluation ? String((run.evaluation as Record<string, unknown>).conf_threshold) : "0.5"} and
          overlap (IoU) ≥ 0.5. Boxes per class in the test images:{" "}
          {Object.entries(pc)
            .map(([n, v]) => `${n} ${v.boxes ?? "–"}`)
            .join(", ")}
          .
        </p>
      ) : (
        <p className="mt-3 text-sm text-mute">
          The model's top answer for each image. Images per class in the test split:{" "}
          {Object.entries(pc)
            .map(([n, v]) => `${n} ${v.images ?? "–"}`)
            .join(", ")}
          .
        </p>
      )}
    </Card>
  );
}

function Mistakes({ run, a }: { run: RunView; a: Analysis }) {
  const [filter, setFilter] = useState<keyof typeof FILTERS>("mistakes");
  const [shown, setShown] = useState(24);
  const list = useMemo(() => a.images.filter(FILTERS[filter].test), [a, filter]);
  const t = a.totals;
  return (
    <>
      <Card title="Confusion matrix">
        <p className="mb-3 text-[15px]">
          Of {t.boxes} boxes in {t.images} {a.split} images, the model missed <b>{t.missed}</b>, gave <b>{t.wrong_class}</b> the wrong class and raised{" "}
          <b>{t.false_alarm}</b> false alarms. {t.images_with_mistakes} images have at least one mistake.
        </p>
        <ConfusionMatrix {...a.matrix} />
      </Card>

      <Card
        title="Mistakes, worst first"
        action={
          <div className="w-56">
            <Label htmlFor="mk-filter">Show</Label>
            <select id="mk-filter" className={inputClass} value={filter} onChange={(e) => (setFilter(e.target.value as keyof typeof FILTERS), setShown(24))}>
              {Object.entries(FILTERS).map(([k, f]) => (
                <option key={k} value={k}>
                  {f.label} ({a.images.filter(f.test).length})
                </option>
              ))}
            </select>
          </div>
        }
      >
        <div className="mb-3">
          <OutcomeLegend />
        </div>
        {list.length === 0 && <p className="text-mute">No images here.</p>}
        <div className="grid grid-cols-[repeat(auto-fill,minmax(240px,1fr))] gap-3">
          {list.slice(0, shown).map((img) => {
            const boxes = [
              ...img.truth.filter((b) => b.outcome === "missed").map((b) => ({ ...b, kind: "truth" as const })),
              ...img.predicted.map((b) => ({ ...b, kind: "pred" as const })),
            ];
            const what = [
              img.missed && `${img.missed} missed`,
              img.false_alarm && `${img.false_alarm} false alarm${img.false_alarm > 1 ? "s" : ""}`,
              img.wrong_class && `${img.wrong_class} wrong class`,
            ].filter(Boolean);
            return (
              <figure key={img.file}>
                <BoxImage
                  src={urls.runImage(run.id, a.split, img.file)}
                  width={img.width}
                  height={img.height}
                  boxes={boxes}
                  alt={`${img.file}: ${what.join(", ") || "all right"}`}
                />
                <figcaption className="mt-1 text-[13px]">
                  <span className={what.length ? "font-semibold" : "text-mute"}>{what.join(" · ") || "all right"}</span>
                  <div className="truncate text-[12px] text-mute" title={img.file}>
                    truth: {img.truth.map((b) => b.label).join(", ") || "nothing"}
                  </div>
                </figcaption>
              </figure>
            );
          })}
        </div>
        {list.length > shown && (
          <Button className="mt-3" onClick={() => setShown((s) => s + 24)}>
            Show more ({list.length - shown} left)
          </Button>
        )}
      </Card>
    </>
  );
}

const CLASS_FILTERS = {
  wrong: { label: "Wrong answers", test: (i: ClassAnalysisImage) => !i.correct },
  unsure: { label: "Right, but unsure (score < 0.6)", test: (i: ClassAnalysisImage) => i.correct && i.score < 0.6 },
  right: { label: "All right", test: (i: ClassAnalysisImage) => i.correct },
};

function ClassMistakes({ run, a }: { run: RunView; a: ClassAnalysis }) {
  const [filter, setFilter] = useState<keyof typeof CLASS_FILTERS>("wrong");
  const [shown, setShown] = useState(24);
  const list = useMemo(() => a.images.filter(CLASS_FILTERS[filter].test), [a, filter]);
  const t = a.totals;
  return (
    <>
      <Card title="Confusion matrix">
        <p className="mb-3 text-[15px]">
          Of {t.images} {a.split} images, the model got <b>{t.images - t.wrong}</b> right and <b>{t.wrong}</b> wrong.
        </p>
        <ConfusionMatrix {...a.matrix} />
      </Card>

      <Card
        title="Mistakes, most confident first"
        action={
          <div className="w-64">
            <Label htmlFor="mk-filter">Show</Label>
            <select id="mk-filter" className={inputClass} value={filter} onChange={(e) => (setFilter(e.target.value as keyof typeof CLASS_FILTERS), setShown(24))}>
              {Object.entries(CLASS_FILTERS).map(([k, f]) => (
                <option key={k} value={k}>
                  {f.label} ({a.images.filter(f.test).length})
                </option>
              ))}
            </select>
          </div>
        }
      >
        {list.length === 0 && <p className="text-mute">No images here.</p>}
        <div className="grid grid-cols-[repeat(auto-fill,minmax(200px,1fr))] gap-3">
          {list.slice(0, shown).map((img) => (
            <figure key={img.file}>
              <img
                src={urls.runImage(run.id, a.split, img.file)}
                alt={`${img.file}: really ${img.truth}, model said ${img.predicted}`}
                loading="lazy"
                className="aspect-square w-full rounded-md bg-unk-bg object-cover"
                style={{ outline: `3px solid ${img.correct ? "var(--box-ok)" : "var(--box-bad)"}`, outlineOffset: "-3px" }}
              />
              <figcaption className="mt-1 text-[13px]">
                <span className={img.correct ? "text-mute" : "font-semibold"}>
                  {img.correct ? "right" : "wrong"}: said {img.predicted} {score(img.score)}
                </span>
                <div className="truncate text-[12px] text-mute" title={img.file}>
                  really {img.truth} ({score(img.truth_score)})
                </div>
              </figcaption>
            </figure>
          ))}
        </div>
        {list.length > shown && (
          <Button className="mt-3" onClick={() => setShown((s) => s + 24)}>
            Show more ({list.length - shown} left)
          </Button>
        )}
      </Card>
    </>
  );
}

function Analysis({ run }: { run: RunView }) {
  const qc = useQueryClient();
  const jobs = useQuery({
    queryKey: ["jobs", run.id, "analyze"],
    queryFn: () => api.jobs(run.id, "analyze"),
    refetchInterval: (q) => (q.state.data?.some((j) => ACTIVE.has(j.status)) ? 2_000 : false),
  });
  const job = jobs.data?.at(-1);
  const busy = Boolean(job && ACTIVE.has(job.status));
  const analysis = useQuery({
    queryKey: ["analysis", run.id, job?.status],
    queryFn: () => api.analysis(run.id),
    retry: false,
  });
  const start = useMutation({
    mutationFn: () => api.startAnalysis(run.id),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["jobs", run.id, "analyze"] }),
  });
  const missing = analysis.error instanceof ApiError && analysis.error.status === 404;

  if (!run.try_media?.length) {
    return <Notice>The mistake gallery and confusion matrix don't support '{run.task}' runs yet.</Notice>;
  }
  if (analysis.data && !busy) {
    return analysis.data.task === "classification" ? <ClassMistakes run={run} a={analysis.data} /> : <Mistakes run={run} a={analysis.data} />;
  }
  return (
    <Card title="Confusion matrix and mistakes">
      {busy ? (
        <div className="grid gap-2">
          <Spinner label={job?.status === "queued" ? "Waiting for this machine" : "Checking every test image"} />
          {job?.last_line && <p className="font-mono text-[13px] text-mute">{job.last_line}</p>}
        </div>
      ) : (
        <div className="grid gap-3">
          {missing && (
            <p>
              The model hasn't been checked image by image yet. This runs it over the {run.eval_split ?? "test"} images once (about a minute per 100
              images on a CPU) and keeps the result.
            </p>
          )}
          {job?.status === "failed" && <Notice tone="bad">The last check failed: {job.error}</Notice>}
          {!missing && analysis.isError && <Notice tone="bad">{(analysis.error as Error).message}</Notice>}
          {start.error && <Notice tone="bad">{(start.error as Error).message}</Notice>}
          <div>
            <Button variant="primary" busy={start.isPending} onClick={() => start.mutate()}>
              <Search className="size-4" aria-hidden /> Find the mistakes
            </Button>
          </div>
        </div>
      )}
    </Card>
  );
}

export default function Evaluate() {
  const [selected] = useSelectedRun();
  const reg = useRegistry();
  const run = useQuery({ queryKey: ["run", selected?.id], queryFn: () => api.run(selected!.id), enabled: Boolean(selected) });
  const r = run.data;
  const task = reg.data?.tasks.find((t) => t.id === r?.task);
  const ev = r?.evaluation?.metrics ?? r?.eval;
  const keys = ev ? [...(task?.metrics ?? []).filter((m) => m in ev), ...Object.keys(ev).filter((k) => !task?.metrics.includes(k))] : [];

  return (
    <>
      <PageHead title="Evaluate" sub="How a trained model does on images it never saw in training: scores, per class, and where it goes wrong." />
      <RunPicker className="mb-4" />
      {run.isPending && selected && <Spinner />}
      {r && (
        <div className="grid gap-4">
          <Card
            title={`Scores on the ${r.eval_split ?? "test"} images`}
            action={
              <Link to={`/runs/${encodeURIComponent(r.id)}`} className="text-sm font-semibold underline">
                Run details · {when(r.finished)}
              </Link>
            }
          >
            {ev ? (
              <div className="grid grid-cols-[repeat(auto-fit,minmax(150px,1fr))] gap-3">
                {keys.map((k) => (
                  <Stat key={k} value={score(ev[k])} label={k} />
                ))}
              </div>
            ) : (
              <p className="text-mute">This run has no scores.</p>
            )}
            {r.eval_split === "valid" && (
              <div className="mt-3">
                <Notice tone="warn">The dataset has no test split, so these are validation scores, which flatter the model.</Notice>
              </div>
            )}
          </Card>
          <PerClass run={r} />
          <Analysis key={r.id} run={r} />
        </div>
      )}
    </>
  );
}
