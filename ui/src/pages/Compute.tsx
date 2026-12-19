// Compute: where training can run. This machine shows its real hardware; other backends come from the
// registry, and "Add backend" builds its form from the adapter's fields (registry/adapters.json).

import { useMutation, useQueryClient } from "@tanstack/react-query";
import { Plus } from "lucide-react";
import { useState } from "react";
import { Link } from "react-router";
import { Badge, Button, Card, inputClass, Label, Notice, PageHead, Spinner } from "@/components/ui";
import { api, ApiError } from "@/lib/api";
import { num } from "@/lib/format";
import { useCompute, useRegistry } from "@/lib/queries";
import type { Adapter, Compute as ComputeT, Setting, SettingValue } from "@/lib/types";

const STATE = {
  idle: { tone: "ok" as const, label: "Idle" },
  busy: { tone: "info" as const, label: "Busy" },
  unavailable: { tone: "unk" as const, label: "Not connected yet" },
};

function Field({ s, value, onChange }: { s: Setting; value: SettingValue; onChange: (v: SettingValue) => void }) {
  const id = `cf-${s.k}`;
  if (s.t === "bool")
    return (
      <label className="flex min-h-11 items-center gap-3">
        <input id={id} type="checkbox" className="size-5 accent-acc" checked={Boolean(value)} onChange={(e) => onChange(e.target.checked)} />
        {s.l}
      </label>
    );
  return (
    <div>
      <Label htmlFor={id}>{s.l}</Label>
      {s.t === "select" ? (
        <select id={id} className={inputClass} value={String(value)} onChange={(e) => onChange(s.o?.find((o) => String(o) === e.target.value) ?? e.target.value)}>
          {(s.o ?? []).map((o) => (
            <option key={String(o)}>{String(o)}</option>
          ))}
        </select>
      ) : (
        <input
          id={id}
          className={inputClass}
          type={s.t === "number" ? "number" : "text"}
          min={s.min}
          max={s.max}
          value={String(value)}
          onChange={(e) => onChange(s.t === "number" ? Number(e.target.value) : e.target.value)}
        />
      )}
    </div>
  );
}

function AddBackend({ adapters, gpus, onDone }: { adapters: Adapter[]; gpus: Record<string, [number, number, number]>; onDone: () => void }) {
  const qc = useQueryClient();
  const choices = adapters.filter((a) => a.id !== "local");
  const [adapterId, setAdapterId] = useState(choices[0]?.id ?? "");
  const adapter = choices.find((a) => a.id === adapterId);
  const [values, setValues] = useState<Record<string, SettingValue>>({});
  const [meta, setMeta] = useState({ id: "", name: "", vram: 16, speed: 1, cost: 0 });
  const val = (s: Setting) => (s.k in values ? values[s.k] : s.d);
  const gpu = adapter?.fields.find((f) => f.k === "gpu");
  const gpuSpec = gpu ? gpus[String(val(gpu))] : undefined;
  const add = useMutation({
    mutationFn: () => {
      const config = Object.fromEntries((adapter?.fields ?? []).map((f) => [f.k, val(f)]));
      return api.addEntry("compute", {
        id: meta.id.trim(),
        name: meta.name.trim() || meta.id.trim(),
        adapter: adapterId,
        gpu: gpu ? String(val(gpu)) : "Set on the backend",
        vram: gpuSpec?.[0] ?? meta.vram,
        speed: gpuSpec?.[1] ?? meta.speed,
        cost: gpuSpec?.[2] ?? meta.cost,
        manual: adapter ? !adapter.auto : false,
        config,
      });
    },
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["compute"] });
      qc.invalidateQueries({ queryKey: ["registry"] });
      onDone();
    },
  });
  const err = add.error as ApiError | null;
  return (
    <Card title="Add a backend">
      <div className="grid gap-3 sm:grid-cols-2">
        <div className="sm:col-span-2">
          <Label htmlFor="ab-adapter">Kind</Label>
          <select id="ab-adapter" className={inputClass} value={adapterId} onChange={(e) => (setAdapterId(e.target.value), setValues({}))}>
            {choices.map((a) => (
              <option key={a.id} value={a.id}>
                {a.name}
                {a.impl ? "" : " (connector not built yet)"}
              </option>
            ))}
          </select>
        </div>
        <div>
          <Label htmlFor="ab-id">Id (letters, numbers, - and _)</Label>
          <input id="ab-id" className={inputClass} value={meta.id} onChange={(e) => setMeta({ ...meta, id: e.target.value })} placeholder="gpu-box" />
        </div>
        <div>
          <Label htmlFor="ab-name">Name</Label>
          <input id="ab-name" className={inputClass} value={meta.name} onChange={(e) => setMeta({ ...meta, name: e.target.value })} />
        </div>
        {adapter?.fields.map((s) => (
          <Field key={s.k} s={s} value={val(s)} onChange={(v) => setValues({ ...values, [s.k]: v })} />
        ))}
        {gpuSpec ? (
          <p className="text-sm text-mute sm:col-span-2">
            From the GPU list: {gpuSpec[0]} GB memory, speed {gpuSpec[1]}× the reference, {gpuSpec[2] ? `$${gpuSpec[2]} per hour` : "no hourly cost"}.
          </p>
        ) : (
          <>
            <div>
              <Label htmlFor="ab-vram">GPU memory (GB)</Label>
              <input id="ab-vram" type="number" min={0} className={inputClass} value={meta.vram} onChange={(e) => setMeta({ ...meta, vram: Number(e.target.value) })} />
            </div>
            <div>
              <Label htmlFor="ab-speed">Speed (× the reference GPU)</Label>
              <input id="ab-speed" type="number" min={0.01} step={0.05} className={inputClass} value={meta.speed} onChange={(e) => setMeta({ ...meta, speed: Number(e.target.value) })} />
            </div>
          </>
        )}
        <div className="sm:col-span-2">
          <Notice>Passwords, keys and tokens are never entered here. Set them up on the machine that runs the backend (environment variables or the tool's own config files).</Notice>
        </div>
        {err && (
          <div className="sm:col-span-2">
            <Notice tone="bad">
              {err.message}
              {err.problems.map((p) => (
                <div key={p}>{p}</div>
              ))}
            </Notice>
          </div>
        )}
        <div>
          <Button variant="primary" busy={add.isPending} disabled={!meta.id.trim() || !adapter} onClick={() => add.mutate()}>
            <Plus className="size-4" aria-hidden /> Add backend
          </Button>
        </div>
      </div>
    </Card>
  );
}

function ComputeCard({ c }: { c: ComputeT }) {
  const st = STATE[c.state];
  const hw = c.hardware;
  return (
    <Card title={c.name} action={<Badge tone={st.tone}>{st.label}</Badge>}>
      <dl className="grid gap-x-4 gap-y-1 text-[15px] sm:grid-cols-[auto_1fr]">
        <dt className="text-mute">Kind</dt>
        <dd>{c.adapter?.name ?? "–"}</dd>
        <dt className="text-mute">GPU</dt>
        <dd>{c.gpu}</dd>
        {c.vram ? (
          <>
            <dt className="text-mute">GPU memory</dt>
            <dd>{num(c.vram, 1)} GB</dd>
          </>
        ) : null}
        {!c.this_machine && (
          <>
            <dt className="text-mute">Speed</dt>
            <dd>{num(c.speed)}× the reference GPU</dd>
            <dt className="text-mute">Cost</dt>
            <dd>{c.cost ? `$${num(c.cost)} per hour` : "free"}</dd>
          </>
        )}
        {hw && (
          <>
            <dt className="text-mute">CPU</dt>
            <dd>
              {hw.cpu} ({hw.cpu_cores} threads)
            </dd>
            <dt className="text-mute">Memory</dt>
            <dd>{num(hw.ram_gb, 0)} GB</dd>
            <dt className="text-mute">System</dt>
            <dd>
              {hw.os} · Python {hw.python} · PyTorch {hw.torch}
            </dd>
          </>
        )}
        {c.config && Object.keys(c.config).length > 0 && (
          <>
            <dt className="text-mute">Settings</dt>
            <dd className="font-mono text-[13px]">
              {Object.entries(c.config)
                .map(([k, v]) => `${k}=${String(v)}`)
                .join("  ")}
            </dd>
          </>
        )}
      </dl>
      {c.note && !c.this_machine && <p className="mt-2 text-sm text-mute">{c.note}</p>}
      {hw?.note && <p className="mt-2 text-sm text-mute">{hw.note}</p>}
      {c.running.length > 0 && (
        <ul className="mt-3 grid gap-1 text-[15px]">
          {c.running.map((j) => (
            <li key={j.job}>
              Running: {j.kind} of{" "}
              <Link className="font-semibold underline" to={`/runs/${encodeURIComponent(j.run_id)}`}>
                {j.run_id}
              </Link>
            </li>
          ))}
        </ul>
      )}
      {c.queued > 0 && <p className="mt-1 text-sm text-mute">{c.queued} waiting</p>}
      {c.problem && c.state === "unavailable" && <p className="mt-3 text-sm text-mute">Can't run jobs yet: {c.problem}</p>}
      {c.manual && <p className="mt-2 text-sm text-mute">Manual: the app prepares a notebook and you run it yourself.</p>}
    </Card>
  );
}

export default function Compute() {
  const compute = useCompute();
  const reg = useRegistry();
  const [adding, setAdding] = useState(false);
  return (
    <>
      <PageHead
        title="Compute"
        sub="Where training runs. This machine is detected when the backend starts; the others come from the registry."
        actions={
          <Button onClick={() => setAdding((a) => !a)}>
            <Plus className="size-4" aria-hidden /> {adding ? "Close" : "Add a backend"}
          </Button>
        }
      />
      {compute.isPending && <Spinner />}
      {compute.isError && <Notice tone="bad">{(compute.error as Error).message}</Notice>}
      <div className="grid gap-4">
        {adding && reg.data && <AddBackend adapters={reg.data.adapters} gpus={reg.data.gpus} onDone={() => setAdding(false)} />}
        <div className="grid gap-4 md:grid-cols-2">
          {compute.data?.map((c) => (
            <ComputeCard key={c.id} c={c} />
          ))}
        </div>
      </div>
    </>
  );
}
