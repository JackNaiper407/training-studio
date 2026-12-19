// Export: turn a finished run into a model you can ship (ONNX first), after a license check (CLAUDE.md D3).

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Download, PackageOpen } from "lucide-react";
import { useState } from "react";
import { RunPicker, useSelectedRun } from "@/components/RunPicker";
import { Button, Card, cn, LicenseBadge, Notice, PageHead, Spinner, StatusBadge } from "@/components/ui";
import { api, ApiError, urls } from "@/lib/api";
import { ACTIVE, when } from "@/lib/format";

const ABOUT: Record<string, string> = {
  onnx: "Runs with ONNX Runtime on ordinary CPUs, NVIDIA GPU servers and edge devices (Windows, macOS, Linux). No PyTorch needed.",
};

export default function Export() {
  const [run] = useSelectedRun();
  const qc = useQueryClient();
  const [fmt, setFmt] = useState<string | null>(null);
  const [accept, setAccept] = useState(false);
  const info = useQuery({
    queryKey: ["export", run?.id],
    queryFn: () => api.exportInfo(run!.id),
    enabled: Boolean(run),
    refetchInterval: (q) => (q.state.data?.jobs.some((j) => ACTIVE.has(j.status)) ? 1_500 : false),
  });
  const go = useMutation({
    mutationFn: () => api.exportRun(run!.id, format!, accept),
    onSuccess: () => qc.invalidateQueries({ queryKey: ["export", run?.id] }),
  });
  const d = info.data;
  const format = fmt && d?.formats.includes(fmt) ? fmt : d?.formats[0];
  const last = d?.jobs[0];
  const busy = Boolean(last && ACTIVE.has(last.status));
  const err = go.error as ApiError | null;

  return (
    <>
      <PageHead title="Export" sub="Package a trained model for where it will run. Models that aren't commercial-safe ask you to confirm first." />
      <RunPicker className="mb-4" />
      {info.isPending && run && <Spinner />}
      {info.isError && <Notice tone="bad">{(info.error as Error).message}</Notice>}
      {d && (
        <div className="grid gap-4">
          <Card title="Format">
            {d.formats.length === 0 ? (
              <Notice>This run's plug-in can't export {d.task} models yet.</Notice>
            ) : (
              <div className="grid gap-2" role="radiogroup" aria-label="Export format">
                {d.formats.map((f) => (
                  <label key={f} className={cn("flex min-h-11 cursor-pointer items-start gap-3 rounded-lg border p-3", f === format ? "border-acc ring-1 ring-acc" : "border-line")}>
                    <input type="radio" name="fmt" className="mt-1 size-5 accent-acc" checked={f === format} onChange={() => setFmt(f)} />
                    <span>
                      <b className="uppercase">{f}</b>
                      <span className="block text-[15px] text-mute">{ABOUT[f] ?? ""}</span>
                    </span>
                  </label>
                ))}
                <p className="text-sm text-mute">More formats (TensorRT, OpenVINO, TorchScript) arrive as plug-in options later.</p>
              </div>
            )}
          </Card>

          <Card title="License check" action={<LicenseBadge lic={d.license_class} />}>
            {d.needs_confirmation ? (
              <div className="grid gap-3">
                <Notice tone="warn">
                  This model is <b>{d.license}</b>. Exporting is allowed, but shipping it in a product may not be. Read the terms first.
                </Notice>
                {d.license_note && <pre className="max-h-56 overflow-auto rounded-lg border border-line p-3 font-mono text-[13px] whitespace-pre-wrap">{d.license_note}</pre>}
                <label className="flex min-h-11 cursor-pointer items-center gap-3">
                  <input type="checkbox" className="size-5 accent-acc" checked={accept} onChange={(e) => setAccept(e.target.checked)} />I understand
                  and accept the license terms of this model and its data.
                </label>
              </div>
            ) : (
              <p className="text-[15px]">
                Model and data are both commercial-safe. The export carries their license notes{d.license_note ? " (LICENSE-NOTE.txt)" : ""}; keep any
                attribution they ask for.
              </p>
            )}
          </Card>

          <Card title="Export">
            <div className="flex flex-wrap items-center gap-3">
              <Button variant="primary" disabled={!format || busy || (d.needs_confirmation && !accept)} busy={go.isPending || busy} onClick={() => go.mutate()}>
                <PackageOpen className="size-4" aria-hidden /> Export {format?.toUpperCase()}
              </Button>
              {busy && last && <span className="font-mono text-[13px] text-mute">{last.log?.at(-1) ?? "Starting…"}</span>}
            </div>
            {err && (
              <div className="mt-3">
                <Notice tone="bad">{err.message}</Notice>
              </div>
            )}
            {last?.status === "failed" && (
              <div className="mt-3">
                <Notice tone="bad">The export failed: {last.error}</Notice>
              </div>
            )}
            {format && d.cli[format] && (
              <div className="mt-4">
                <p className="mb-1 text-sm text-mute">Same thing from a terminal:</p>
                <code className="block overflow-x-auto rounded-lg bg-[#0d1c24] p-3 font-mono text-[13px] text-[#d8e6ec]">uv run {d.cli[format]}</code>
              </div>
            )}
          </Card>

          {d.exports.length > 0 && (
            <Card title="Exported">
              <ul className="grid gap-3">
                {d.exports.map((e) => (
                  <li key={e.folder} className="flex flex-wrap items-center justify-between gap-3 rounded-lg border border-line p-3">
                    <div className="min-w-0">
                      <div className="flex items-center gap-2">
                        <b className="uppercase">{e.format}</b> <span className="text-sm text-mute">{when(e.created)}</span>
                        <LicenseBadge lic={e.license_class} />
                      </div>
                      <div className="mt-1 font-mono text-[12px] break-all text-mute">{e.folder}</div>
                      {e.check && <div className="text-[13px] text-mute">Checked against the original model: {e.check}</div>}
                    </div>
                    <a
                      href={urls.exportZip(d.run, e.format)}
                      download
                      className="inline-flex min-h-11 items-center gap-2 rounded-lg border border-line bg-panel px-4 font-semibold hover:border-mute"
                    >
                      <Download className="size-4" aria-hidden /> Download .zip
                    </a>
                  </li>
                ))}
              </ul>
              <p className="mt-3 text-sm text-mute">
                Try an export without PyTorch: <code className="font-mono">uv run studio predict &lt;folder&gt; --input video.mp4</code>
              </p>
            </Card>
          )}

          {d.jobs.length > 0 && (
            <details>
              <summary className="cursor-pointer text-sm font-semibold">Export history</summary>
              <ul className="mt-2 grid gap-1 text-[15px]">
                {d.jobs.map((j) => (
                  <li key={j.id} className="flex items-center gap-3">
                    <StatusBadge status={j.status} /> {String(j.args.format).toUpperCase()} · {when(j.created)}
                    {j.error && <span className="text-sm text-bad">{j.error}</span>}
                  </li>
                ))}
              </ul>
            </details>
          )}
        </div>
      )}
    </>
  );
}
