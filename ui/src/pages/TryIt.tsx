// Try it: upload an image or a video and run a trained model on it. Detection: images come back with boxes drawn,
// videos with a timeline of the moments the alert classes were seen. Classification: the model's best answers.

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Download, Square, Upload } from "lucide-react";
import { useEffect, useRef, useState, type MouseEvent, type RefObject } from "react";
import { RunPicker, useSelectedRun } from "@/components/RunPicker";
import { HBars } from "@/components/viz";
import { Badge, Button, Card, cn, inputClass, Label, Notice, PageHead, Spinner, StatusBadge } from "@/components/ui";
import { api, ApiError, urls } from "@/lib/api";
import { ACTIVE, score, when } from "@/lib/format";
import type { CheckedFrame, ClassifyResult, DetectResult, Job, PredictResult, Segment } from "@/lib/types";

function size(bytes: number) {
  return bytes > 1e9 ? `${(bytes / 1e9).toFixed(1)} GB` : bytes > 1e6 ? `${(bytes / 1e6).toFixed(1)} MB` : `${Math.ceil(bytes / 1e3)} kB`;
}

/** 75.4 -> "1:15", 3725 -> "1:02:05". */
export function clock(seconds: number) {
  const t = Math.max(0, Math.floor(seconds));
  const h = Math.floor(t / 3600);
  const m = Math.floor((t % 3600) / 60);
  const sec = String(t % 60).padStart(2, "0");
  return h ? `${h}:${String(m).padStart(2, "0")}:${sec}` : `${m}:${sec}`;
}

/** The classes seen during an alert. Newer results record them (with hits); for older ones, the classes whose
 *  own time ranges overlap the alert. */
export function alertClasses(a: Segment, perClass?: Record<string, Segment[]>, alertClassNames?: string[]) {
  if (a.classes?.length) return a.classes.map((c) => ({ label: c.label, hits: c.hits as number | undefined }));
  return Object.entries(perClass ?? {})
    .filter(([c, segs]) => (!alertClassNames || alertClassNames.includes(c)) && segs.some((x) => x.start < a.end && x.end > a.start))
    .map(([label]) => ({ label, hits: undefined as number | undefined }));
}

/** Alert segments on a strip as long as the video. Click an alert to jump to its start, or anywhere on the strip
 *  to jump there; with `current`, a playhead shows where the video is. */
export function Timeline({
  duration,
  segments,
  onSeek,
  current,
}: {
  duration: number;
  segments: Segment[];
  onSeek?: (t: number) => void;
  current?: number;
}) {
  const seekTo = (e: MouseEvent<HTMLDivElement>) => {
    if (!onSeek) return;
    const box = e.currentTarget.getBoundingClientRect();
    if (box.width > 0) onSeek(Math.min(duration, Math.max(0, ((e.clientX - box.left) / box.width) * duration)));
  };
  const playhead = current !== undefined && duration > 0 ? Math.min(100, Math.max(0, (100 * current) / duration)) : null;
  return (
    <div>
      <div
        className={cn("relative h-9 rounded-md bg-unk-bg", onSeek && "cursor-pointer")}
        role="list"
        aria-label="Moments with an alert"
        onClick={seekTo}
        data-testid="timeline-strip"
      >
        {playhead !== null && (
          <div className="pointer-events-none absolute inset-y-0 left-0 rounded-l-md bg-ink/10" style={{ width: `${playhead}%` }} aria-hidden />
        )}
        {segments.map((s) => (
          <button
            key={`${s.start}-${s.end}`}
            type="button"
            role="listitem"
            onClick={(e) => {
              e.stopPropagation();
              onSeek?.(s.start);
            }}
            className="absolute top-0 h-full min-w-1.5 rounded-md bg-bad hover:brightness-110"
            style={{ left: `${(100 * s.start) / duration}%`, width: `${(100 * Math.max(s.end - s.start, 0.01)) / duration}%` }}
            title={`${s.start_time} → ${s.end_time}${s.classes?.length ? ` · ${s.classes.map((c) => c.label).join(", ")}` : ""} (peak score ${s.peak_score.toFixed(2)})`}
            aria-label={`Alert from ${s.start_time} to ${s.end_time}`}
          />
        ))}
        {playhead !== null && (
          <div
            className="pointer-events-none absolute -inset-y-1 w-0.5 -translate-x-1/2 rounded-full bg-ink"
            style={{ left: `${playhead}%` }}
            role="presentation"
            data-testid="playhead"
          />
        )}
      </div>
      <div className="mt-1 flex justify-between text-[12px] text-mute tabular-nums">
        <span>0:00</span>
        {current !== undefined && (
          <span className="font-semibold text-ink" aria-live="off">
            {clock(current)} / {clock(duration)}
          </span>
        )}
        <span>{clock(duration)}</span>
      </div>
    </div>
  );
}

/** The checked frame to show at time `t`: the last one at or before `t`, if it is at most `maxGap` seconds old
 *  (frames are checked about 5 times a second; between checks the last boxes stay up). -1 = none. */
export function frameAt(frames: CheckedFrame[], t: number, maxGap: number) {
  let lo = 0;
  let hi = frames.length - 1;
  let found = -1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (frames[mid].time <= t + 1e-3) {
      found = mid;
      lo = mid + 1;
    } else hi = mid - 1;
  }
  return found >= 0 && t - frames[found].time <= maxGap ? found : -1;
}

export function parseFrames(text: string): CheckedFrame[] {
  return text
    .split("\n")
    .filter((line) => line.trim())
    .map((line) => JSON.parse(line) as CheckedFrame)
    .sort((a, b) => a.time - b.time);
}

/** The model's boxes drawn over the playing video, following its current time. The SVG uses the video's own
 *  pixel coordinates and the same letterboxing as the video, so boxes line up at any window size. */
function DetectionOverlay({
  video,
  frames,
  width,
  height,
  maxGap,
  alertClasses: alertSet,
}: {
  video: RefObject<HTMLVideoElement | null>;
  frames: CheckedFrame[];
  width: number;
  height: number;
  maxGap: number;
  alertClasses: string[];
}) {
  const [index, setIndex] = useState(-1);
  useEffect(() => {
    let raf = 0;
    let last = -2;
    const tick = () => {
      const v = video.current;
      if (v) {
        const i = frameAt(frames, v.currentTime, maxGap);
        if (i !== last) {
          last = i;
          setIndex(i); // re-renders only when the shown frame changes (about 5 times a second while playing)
        }
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [video, frames, maxGap]);
  const dets = index >= 0 ? frames[index].detections : [];
  const font = Math.max(14, Math.round(width / 70));
  return (
    <svg
      className="pointer-events-none absolute inset-0 h-full w-full"
      viewBox={`0 0 ${width} ${height}`}
      preserveAspectRatio="xMidYMid meet"
      aria-hidden
      data-testid="detection-overlay"
    >
      {dets.map((d, i) => {
        const [x1, y1, x2, y2] = d.box;
        const color = alertSet.includes(d.label) ? "#e5484d" : "#30a46c";
        const text = `${d.label} ${d.score.toFixed(2)}`;
        const labelW = text.length * font * 0.6 + font * 0.6;
        const labelY = y1 - font * 1.3 >= 0 ? y1 - font * 1.3 : y1; // above the box, or inside it at the top edge
        return (
          <g key={`${d.label}-${i}`}>
            <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} fill="none" stroke={color} strokeWidth={3} vectorEffect="non-scaling-stroke" />
            <rect x={x1} y={labelY} width={labelW} height={font * 1.3} fill={color} />
            <text x={x1 + font * 0.3} y={labelY + font * 1.0} fill="#fff" fontSize={font} fontWeight={600} fontFamily="system-ui, sans-serif">
              {text}
            </text>
          </g>
        );
      })}
    </svg>
  );
}

function VideoResult({ job, r }: { job: Job; r: DetectResult }) {
  const video = useRef<HTMLVideoElement>(null);
  const [playable, setPlayable] = useState(true);
  const [current, setCurrent] = useState(0);
  const [showBoxes, setShowBoxes] = useState(true);
  const s = r.summary;
  const alerts = s.alerts ?? [];
  const detectionsUrl = s.files?.detections ? urls.jobFile(job.id, s.files.detections) : null;
  const frames = useQuery({
    queryKey: ["checked-frames", detectionsUrl],
    enabled: !!detectionsUrl && playable,
    staleTime: Infinity,
    queryFn: async () => {
      const res = await fetch(detectionsUrl!);
      if (!res.ok) throw new Error(`couldn't load the detections (${res.status})`);
      return parseFrames(await res.text());
    },
  });
  const fps = s.video?.fps || 25;
  const checkEvery = s.settings?.check_every_frames ?? Math.max(1, Math.round(fps / (s.settings?.checks_per_second || 5)));
  const maxGap = (1.5 * checkEvery) / fps;
  const seek = (t: number) => {
    if (video.current) {
      video.current.currentTime = t;
      setCurrent(t);
      void video.current.play().catch(() => {});
    }
  };
  return (
    <div className="grid gap-4">
      <div className="flex flex-wrap items-center gap-2">
        {alerts.length ? <Badge tone="bad">{alerts.length} alert{alerts.length > 1 ? "s" : ""}</Badge> : <Badge tone="ok">No alerts</Badge>}
        <span className="text-sm text-mute">
          {s.video?.duration_time} · checked {s.settings?.frames_checked} frames ({s.settings?.checks_per_second} per second) · alert classes:{" "}
          {(s.alert_classes ?? []).join(", ")}
        </span>
      </div>
      {playable && (
        <label className="flex w-fit items-center gap-2 text-sm font-semibold">
          <input type="checkbox" className="size-4" checked={showBoxes} onChange={(e) => setShowBoxes(e.target.checked)} />
          Show the model's boxes on the video
          {frames.isPending && detectionsUrl && <span className="font-normal text-mute">(loading…)</span>}
          {frames.isError && <span className="font-normal text-bad">({(frames.error as Error).message})</span>}
        </label>
      )}
      {playable ? (
        <div className="relative">
          <video
            ref={video}
            src={urls.jobFile(job.id, job.input!.file)}
            controls
            className="block max-h-[480px] w-full rounded-lg bg-black"
            onError={() => setPlayable(false)}
            onTimeUpdate={(e) => setCurrent(e.currentTarget.currentTime)}
            onSeeked={(e) => setCurrent(e.currentTarget.currentTime)}
          />
          {showBoxes && frames.data && s.video && (
            <DetectionOverlay
              video={video}
              frames={frames.data}
              width={s.video.width}
              height={s.video.height}
              maxGap={maxGap}
              alertClasses={s.alert_classes ?? []}
            />
          )}
        </div>
      ) : (
        <Notice>This browser can't play the uploaded video format. The time ranges below still apply; download the annotated copy to watch it in VLC.</Notice>
      )}
      {s.video && <Timeline duration={s.video.duration} segments={alerts} onSeek={playable ? seek : undefined} current={playable ? current : undefined} />}
      {alerts.length > 0 && (
        <table className="w-full max-w-3xl text-left text-[15px]">
          <thead className="text-sm text-mute">
            <tr>
              <th className="py-1.5 pr-4 font-semibold">From</th>
              <th className="py-1.5 pr-4 font-semibold">To</th>
              <th className="py-1.5 pr-4 font-semibold">Length</th>
              <th className="py-1.5 pr-4 font-semibold">Detected</th>
              <th className="py-1.5 font-semibold">Peak score</th>
            </tr>
          </thead>
          <tbody>
            {alerts.map((a) => {
              const active = playable && current >= a.start && current < a.end;
              const classes = alertClasses(a, s.per_class, s.alert_classes ?? undefined);
              return (
              <tr key={a.start} className={cn("border-t border-line", active && "bg-bad/10")} aria-current={active ? "true" : undefined}>
                <td className="py-1.5 pr-4">
                  {playable ? (
                    <button type="button" className="font-semibold underline" onClick={() => seek(a.start)}>
                      {a.start_time}
                    </button>
                  ) : (
                    a.start_time
                  )}
                </td>
                <td className="py-1.5 pr-4">{a.end_time}</td>
                <td className="py-1.5 pr-4">{a.duration.toFixed(1)} s</td>
                <td className="py-1.5 pr-4">
                  {classes.length ? (
                    <span className="flex flex-wrap gap-1">
                      {classes.map((c) => (
                        <Badge key={c.label} tone="bad">
                          {c.label}
                          {c.hits !== undefined && <span className="ml-1 font-normal tabular-nums opacity-80">×{c.hits}</span>}
                        </Badge>
                      ))}
                    </span>
                  ) : (
                    <span className="text-mute">—</span>
                  )}
                </td>
                <td className="py-1.5 tabular-nums">{a.peak_score.toFixed(2)}</td>
              </tr>
              );
            })}
          </tbody>
        </table>
      )}
      {s.per_class && (
        <details>
          <summary className="cursor-pointer text-sm font-semibold">Per class</summary>
          <ul className="mt-2 grid gap-1 text-[15px]">
            {Object.entries(s.per_class).map(([c, segs]) => (
              <li key={c}>
                <b>{c}</b>: {segs.length ? segs.map((x) => `${x.start_time}–${x.end_time}`).join(", ") : "not seen"}
              </li>
            ))}
          </ul>
        </details>
      )}
      <div className="flex flex-wrap gap-2">
        {s.files && (
          <a className="inline-flex min-h-11 items-center gap-2 rounded-lg border border-line bg-panel px-4 font-semibold hover:border-mute" href={urls.jobFile(job.id, s.files.video)} download>
            <Download className="size-4" aria-hidden /> Annotated video (MP4, plays in VLC)
          </a>
        )}
        {s.files && (
          <a className="inline-flex min-h-11 items-center gap-2 rounded-lg border border-line bg-panel px-4 font-semibold hover:border-mute" href={urls.jobFile(job.id, `${s.files.video.replace(/-annotated\.mp4$/, "")}-segments.json`)} download>
            <Download className="size-4" aria-hidden /> Time ranges (JSON)
          </a>
        )}
      </div>
    </div>
  );
}

function ClassResult({ job, r }: { job: Job; r: ClassifyResult }) {
  return (
    <div className="grid gap-4">
      {r.summary.images.map((img) => (
        <div key={img.file} className="grid gap-4 md:grid-cols-[minmax(0,2fr)_minmax(220px,1fr)]">
          <img src={urls.jobFile(job.id, job.input!.file)} alt={`${img.file}: the model says ${img.label}`} className="max-h-[480px] w-full rounded-lg object-contain" />
          <div>
            <p className="mb-1 text-sm text-mute">The model says</p>
            <p className="mb-3 text-2xl font-bold">
              {img.label} <span className="text-lg font-semibold tabular-nums text-mute">{score(img.score)}</span>
            </p>
            {img.alert && (
              <div className="mb-3">
                <Badge tone="bad">Alert</Badge>
              </div>
            )}
            <h3 className="mb-1 font-semibold">Its top answers</h3>
            <HBars label="Scores of the model's top answers" rows={img.top.map((g) => ({ key: g.label, label: g.label, value: g.score }))} max={1} format={score} />
          </div>
        </div>
      ))}
    </div>
  );
}

function ImageResult({ job, r }: { job: Job; r: DetectResult }) {
  return (
    <div className="grid gap-4">
      {(r.summary.images ?? []).map((img) => (
        <div key={img.annotated} className="grid gap-4 md:grid-cols-[minmax(0,2fr)_minmax(220px,1fr)]">
          <img src={urls.jobFile(job.id, img.annotated)} alt={`${img.file} with the model's boxes`} className="w-full rounded-lg" />
          <div>
            <div className="mb-2">{img.alert ? <Badge tone="bad">Alert</Badge> : <Badge tone="ok">No alert</Badge>}</div>
            {img.detections.length ? (
              <ul className="grid gap-1 text-[15px]">
                {img.detections.map((d, i) => (
                  <li key={i} className="flex justify-between gap-3 border-b border-line py-1">
                    <span>{d.label}</span>
                    <span className="tabular-nums">{d.score.toFixed(2)}</span>
                  </li>
                ))}
              </ul>
            ) : (
              <p className="text-mute">Nothing found at score ≥ {r.summary.threshold}.</p>
            )}
          </div>
        </div>
      ))}
    </div>
  );
}

function Result({ job }: { job: Job }) {
  const qc = useQueryClient();
  const stop = useMutation({ mutationFn: () => api.stopJob(job.id), onSuccess: () => qc.invalidateQueries({ queryKey: ["predictions"] }) });
  const r = job.result as PredictResult | null | undefined;
  return (
    <Card
      title={job.input?.name ?? `Job ${job.id}`}
      action={
        <span className="flex items-center gap-2">
          <span className="text-sm text-mute">
            {when(job.created)}
            {r?.what !== "classes" && ` · score ≥ ${job.conf}`}
          </span>
          <StatusBadge status={job.status} />
        </span>
      }
    >
      {ACTIVE.has(job.status) && (
        <div className="flex flex-wrap items-center gap-3">
          <Spinner label={job.status === "queued" ? "Waiting for this machine" : job.input?.media === "video" ? "Checking the video" : "Looking"} />
          {job.last_line && <span className="font-mono text-[13px] text-mute">{job.last_line}</span>}
          <Button size="sm" variant="danger" busy={stop.isPending} onClick={() => stop.mutate()}>
            <Square className="size-3.5" aria-hidden /> Stop
          </Button>
        </div>
      )}
      {job.status === "failed" && <Notice tone="bad">{job.error ?? "It failed; see the log."}</Notice>}
      {job.status === "cancelled" && <p className="text-mute">Stopped.</p>}
      {job.status === "finished" && r?.what === "video" && <VideoResult job={job} r={r} />}
      {job.status === "finished" && r?.what === "images" && <ImageResult job={job} r={r} />}
      {job.status === "finished" && r?.what === "classes" && <ClassResult job={job} r={r} />}
    </Card>
  );
}

export default function TryIt() {
  const [run] = useSelectedRun();
  const qc = useQueryClient();
  const input = useRef<HTMLInputElement>(null);
  const [file, setFile] = useState<File | null>(null);
  const [conf, setConf] = useState(0.5);
  const [drag, setDrag] = useState(false);
  const [open, setOpen] = useState<number | null>(null);
  const preds = useQuery({
    queryKey: ["predictions", run?.id],
    queryFn: () => api.predictions(run!.id),
    enabled: Boolean(run),
    refetchInterval: (q) => (q.state.data?.some((j) => ACTIVE.has(j.status)) ? 1_500 : false),
  });
  const go = useMutation({
    mutationFn: () => api.predict(run!.id, file!, conf),
    onSuccess: (job) => {
      setFile(null);
      setOpen(job.id);
      if (input.current) input.current.value = "";
      qc.invalidateQueries({ queryKey: ["predictions", run?.id] });
    },
  });
  const jobs = preds.data ?? [];
  const media = run?.try_media ?? ["image", "video"];
  const what = media.join(" or ");
  // Class answers have no score cut-off: the model always gives its best guesses.
  const scored = run?.task !== "classification";
  const current = jobs.find((j) => j.id === open) ?? jobs[0];
  const err = go.error as ApiError | null;

  return (
    <>
      <PageHead title="Try it" sub="Run a trained model on your own image or video. For video you get the moments it saw something, on a timeline." />
      <RunPicker className="mb-4" filter={(r) => Boolean(r.try_media?.length)} />
      {run && (
        <div className="grid gap-4">
          <Card title="Your file">
            <div
              onDragOver={(e) => (e.preventDefault(), setDrag(true))}
              onDragLeave={() => setDrag(false)}
              onDrop={(e) => {
                e.preventDefault();
                setDrag(false);
                if (e.dataTransfer.files[0]) setFile(e.dataTransfer.files[0]);
              }}
              className={cn("grid place-items-center gap-2 rounded-xl border-2 border-dashed p-6 text-center", drag ? "border-acc bg-sea" : "border-line")}
            >
              <Upload className="size-7 text-mute" aria-hidden />
              <p>
                Drop {media.length > 1 ? "an image or a video" : `an ${what}`} here, or{" "}
                <button type="button" className="font-semibold underline" onClick={() => input.current?.click()}>
                  choose a file
                </button>
                .
              </p>
              <input
                ref={input}
                type="file"
                className="sr-only"
                accept={media.includes("video") ? "image/*,video/*,.mkv,.avi,.mpg,.mpeg,.wmv" : "image/*"}
                aria-label={what[0].toUpperCase() + what.slice(1)}
                onChange={(e) => setFile(e.target.files?.[0] ?? null)}
              />
              {file && (
                <p className="text-[15px]">
                  <b>{file.name}</b> · {size(file.size)}
                </p>
              )}
            </div>
            <div className="mt-4 flex flex-wrap items-end gap-4">
              {scored && (
              <div className="w-64">
                <Label htmlFor="ti-conf">Minimum score: {conf.toFixed(2)}</Label>
                <input
                  id="ti-conf"
                  type="range"
                  min={0.05}
                  max={0.95}
                  step={0.05}
                  value={conf}
                  onChange={(e) => setConf(Number(e.target.value))}
                  className={cn(inputClass, "min-h-0 border-0 px-0 accent-acc")}
                />
              </div>
              )}
              <Button variant="primary" disabled={!file} busy={go.isPending} onClick={() => go.mutate()}>
                Run the model
              </Button>
            </div>
            {scored && <p className="mt-2 text-sm text-mute">Lower the score to see more of what the model guesses; raise it for fewer false alarms.</p>}
            {err && (
              <div className="mt-3">
                <Notice tone="bad">
                  {err.message}
                  {err.problems.map((p) => (
                    <div key={p}>{p}</div>
                  ))}
                </Notice>
              </div>
            )}
          </Card>

          {current && <Result key={current.id} job={current} />}

          {jobs.length > 1 && (
            <Card title="Earlier tries">
              <ul className="grid gap-1">
                {jobs.map((j) => (
                  <li key={j.id}>
                    <button
                      type="button"
                      onClick={() => setOpen(j.id)}
                      className={cn("flex min-h-11 w-full items-center justify-between gap-3 rounded-lg px-3 text-left hover:bg-unk-bg", j.id === current?.id && "bg-sea")}
                    >
                      <span className="truncate">
                        {j.input?.name} <span className="text-sm text-mute">· {when(j.created)}</span>
                      </span>
                      <StatusBadge status={j.status} />
                    </button>
                  </li>
                ))}
              </ul>
            </Card>
          )}
        </div>
      )}
    </>
  );
}
