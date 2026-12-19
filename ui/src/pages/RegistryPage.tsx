// Plug-in registry: everything the other screens offer comes from here (CLAUDE.md D1). Browse each kind of
// entry, see how it's used, and add a new one as JSON; the backend validates it before saving.

import { useMutation, useQueryClient } from "@tanstack/react-query";
import { useState } from "react";
import { Badge, Button, Card, cn, LicenseBadge, Notice, PageHead, Spinner } from "@/components/ui";
import { api, ApiError } from "@/lib/api";
import { useRegistry } from "@/lib/queries";
import type { LicenseClass, Registry } from "@/lib/types";

type Kind = "task" | "plugin" | "model" | "adapter" | "compute" | "dataset" | "project";
type Entry = Record<string, unknown> & { id: string; name: string };

export const KINDS: { kind: Kind; coll: keyof Omit<Registry, "gpus">; title: string; how: string; example: Record<string, unknown> }[] = [
  {
    kind: "task",
    coll: "tasks",
    title: "Tasks",
    how: "A kind of problem. Its metrics decide the score cards on Evaluate and Compare; its kind decides what Try it accepts.",
    example: { id: "my-task", name: "My task", formats: ["CSV"], metrics: ["Accuracy"], kind: "tabular" },
  },
  {
    kind: "plugin",
    coll: "plugins",
    title: "Framework plug-ins",
    how: "A training library. Its settings build the Train screen's form; impl names the Python class that trains (none = listed, can't train yet).",
    example: {
      id: "my-plugin",
      name: "My framework",
      license: "MIT",
      tasks: ["classification"],
      settings: [{ k: "epochs", l: "Epochs", t: "number", d: 10, min: 1, max: 500, p: { fast: 5, balanced: 10, accurate: 30 } }],
    },
  },
  {
    kind: "model",
    coll: "models",
    title: "Models",
    how: "A starting point to train from, shown in the Train screen's model picker with its license class.",
    example: { id: "my-model", name: "My model", ref: "org/model-name", task: "detection", plugin: "hf", source: "Hugging Face Hub", lic: "grey", license: "check the model card" },
  },
  {
    kind: "adapter",
    coll: "adapters",
    title: "Compute adapters",
    how: "A kind of backend. Its fields build the Compute screen's \"Add a backend\" form; impl names the class that runs jobs.",
    example: { id: "my-adapter", name: "My cluster", auto: true, fields: [{ k: "queue", l: "Queue", t: "text", d: "default" }] },
  },
  {
    kind: "compute",
    coll: "compute",
    title: "Compute backends",
    how: "A configured place to train, picked on the Train screen. Memory, speed and cost feed the estimates.",
    example: { id: "my-gpu", name: "My GPU box", adapter: "ssh", gpu: "RTX 3090 24GB", vram: 24, speed: 0.7, cost: 0 },
  },
  {
    kind: "dataset",
    coll: "datasets",
    title: "Datasets",
    how: "Training data with its license class. path says where the files are on this machine; the Data screen reads them.",
    example: { id: "my-data", name: "My data", task: "detection", format: "COCO JSON", size: 1000, split: [80, 10, 10], license: "CC BY 4.0", lic: "green", path: "data/my-data" },
  },
  {
    kind: "project",
    coll: "projects",
    title: "Projects",
    how: "Groups the screens around one task and dataset (the switcher in the top bar).",
    example: { id: "my-project", name: "My project", task: "detection", dataset: "smoking" },
  },
];

function detail(kind: Kind, e: Entry): string {
  const v = (k: string) => e[k];
  switch (kind) {
    case "task":
      return `${v("kind")} · ${(v("metrics") as string[]).join(", ")}`;
    case "plugin":
      return `${v("license")} · ${(v("tasks") as string[]).join(", ")} · ${(v("settings") as unknown[]).length} settings`;
    case "model":
      return `${v("ref")} · ${v("task")} · ${v("plugin")}${v("source") ? ` · ${v("source")}` : ""}`;
    case "adapter":
      return `${(v("fields") as unknown[]).length} fields${v("auto") === false ? " · manual" : ""}`;
    case "compute":
      return `${v("adapter")} · ${v("gpu")}`;
    case "dataset":
      return `${v("task")} · ${v("format")}${v("path") ? ` · ${v("path")}` : ""}`;
    case "project":
      return `${v("task")} · ${v("dataset")}`;
  }
}

function canWork(kind: Kind, e: Entry) {
  if (kind === "plugin") return e.impl ? <Badge tone="ok">Can train</Badge> : <Badge>Can't train yet</Badge>;
  if (kind === "adapter") return e.impl ? <Badge tone="ok">Can run jobs</Badge> : <Badge>Not connected yet</Badge>;
  return null;
}

export default function RegistryPage() {
  const reg = useRegistry();
  const qc = useQueryClient();
  const [kind, setKind] = useState<Kind>("model");
  const k = KINDS.find((x) => x.kind === kind)!;
  const [text, setText] = useState(JSON.stringify(k.example, null, 2));
  const [parseError, setParseError] = useState<string | null>(null);
  const add = useMutation({
    mutationFn: (entry: Record<string, unknown>) => api.addEntry(kind, entry),
    onSuccess: () => {
      qc.invalidateQueries({ queryKey: ["registry"] });
      qc.invalidateQueries({ queryKey: ["datasets"] });
      qc.invalidateQueries({ queryKey: ["compute"] });
    },
  });
  const pick = (next: Kind) => {
    setKind(next);
    setText(JSON.stringify(KINDS.find((x) => x.kind === next)!.example, null, 2));
    setParseError(null);
    add.reset();
  };
  const submit = () => {
    let entry: unknown;
    try {
      entry = JSON.parse(text);
    } catch (e) {
      setParseError(`Not valid JSON: ${(e as Error).message}`);
      return;
    }
    if (!entry || typeof entry !== "object" || Array.isArray(entry)) {
      setParseError("Give one entry: a JSON object { … }.");
      return;
    }
    setParseError(null);
    add.mutate(entry as Record<string, unknown>);
  };
  const entries = (reg.data?.[k.coll] ?? []) as unknown as Entry[];
  const err = add.error as ApiError | null;

  return (
    <>
      <PageHead title="Plug-in registry" sub="Everything the other screens offer comes from these entries (the JSON files in registry/). Add one to extend the app without code changes." />
      {reg.isPending && <Spinner />}
      {reg.data && (
        <div className="grid gap-4">
          <div className="grid grid-cols-[repeat(auto-fill,minmax(150px,1fr))] gap-2" role="tablist" aria-label="Kinds of entry">
            {KINDS.map((x) => (
              <button
                key={x.kind}
                type="button"
                role="tab"
                aria-selected={x.kind === kind}
                onClick={() => pick(x.kind)}
                className={cn("rounded-xl border bg-panel p-3 text-left hover:border-mute", x.kind === kind ? "border-acc ring-1 ring-acc" : "border-line")}
              >
                <b className="block text-[26px] leading-tight">{(reg.data[x.coll] as unknown[]).length}</b>
                <span className="text-sm">{x.title}</span>
              </button>
            ))}
          </div>

          <Card title={k.title}>
            <p className="mb-3 text-[15px] text-mute">{k.how}</p>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-[15px]">
                <thead className="text-sm text-mute">
                  <tr>
                    <th className="py-2 pr-4 font-semibold">Name</th>
                    <th className="py-2 pr-4 font-semibold">Id</th>
                    <th className="py-2 pr-4 font-semibold">Details</th>
                    <th className="py-2 font-semibold" />
                  </tr>
                </thead>
                <tbody>
                  {entries.map((e) => (
                    <tr key={e.id} className="border-t border-line">
                      <td className="py-2 pr-4 font-semibold">{e.name}</td>
                      <td className="py-2 pr-4 font-mono text-[13px]">{e.id}</td>
                      <td className="py-2 pr-4 text-sm text-mute">{detail(kind, e)}</td>
                      <td className="py-2">
                        {"lic" in e ? <LicenseBadge lic={e.lic as LicenseClass} text={e.license as string} /> : canWork(kind, e)}
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </Card>

          <Card title={`Add to ${k.title.toLowerCase()}`}>
            <p className="mb-2 text-[15px] text-mute">
              Edit the example and press Validate and add. The backend checks it against everything else (known task, plug-in, license class, unique id)
              and saves it to registry/{k.coll}.json.
            </p>
            <textarea
              aria-label={`New ${kind} entry as JSON`}
              className="min-h-56 w-full rounded-lg border border-line bg-panel p-3 font-mono text-[13px] outline-none focus-visible:border-acc"
              spellCheck={false}
              value={text}
              onChange={(e) => setText(e.target.value)}
            />
            <div className="mt-3 grid gap-3">
              {parseError && <Notice tone="bad">{parseError}</Notice>}
              {err && (
                <Notice tone="bad">
                  {err.message}
                  {err.problems.map((p) => (
                    <div key={p}>{p}</div>
                  ))}
                </Notice>
              )}
              {add.isSuccess && <Notice>Added to registry/{add.data.file}.</Notice>}
              <div>
                <Button variant="primary" busy={add.isPending} onClick={submit}>
                  Validate and add
                </Button>
              </div>
            </div>
          </Card>
        </div>
      )}
    </>
  );
}
