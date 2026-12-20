// Data: the project's datasets, what's really in their files (splits, class balance, warnings), a preview of
// images with their boxes, and adding a dataset from a folder on this machine.

import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Combine, Download, FolderPlus } from "lucide-react";
import { useState } from "react";
import { useSearchParams } from "react-router";
import { BoxImage, HBars, SERIES } from "@/components/viz";
import { Badge, Button, Card, cn, inputClass, Label, LicenseBadge, Notice, PageHead, Spinner } from "@/components/ui";
import { api, ApiError, urls } from "@/lib/api";
import { useDatasets, useProject, useRegistry } from "@/lib/queries";
import type { Dataset, DatasetCheck, LicenseClass, MergeRecipe } from "@/lib/types";
import MergeDatasets from "./MergeDatasets";

const SPLIT_NAME: Record<string, string> = { train: "Training", valid: "Validation", test: "Test" };

/** Train / validation / test percentages that add up to exactly 100. */
export function splitPercent(splits: DatasetCheck["splits"]): [number, number, number] {
  const n = ["train", "valid", "test"].map((k) => splits[k]?.images ?? 0);
  const total = n.reduce((a, b) => a + b, 0) || 1;
  const p = n.map((x) => Math.round((100 * x) / total));
  const biggest = p.indexOf(Math.max(...p));
  p[biggest] += 100 - p.reduce((a, b) => a + b, 0);
  return [p[0], p[1], p[2]];
}

export function Problems({ error }: { error: unknown }) {
  if (!error) return null;
  const e = error as ApiError;
  return (
    <Notice tone="bad">
      {e.message}
      {e.problems?.map((p) => (
        <div key={p}>{p}</div>
      ))}
    </Notice>
  );
}

function FileStats({ check }: { check: DatasetCheck }) {
  // Detection formats count boxes; folder-per-class datasets count images per class.
  const boxes = Object.values(check.splits).some((v) => v.boxes !== undefined);
  return (
    <div className="grid gap-4 lg:grid-cols-2">
      <div>
        <h3 className="mb-2 font-semibold">Splits</h3>
        <table className="w-full text-left text-[15px]">
          <thead className="text-sm text-mute">
            <tr>
              <th className="py-1.5 pr-3 font-semibold">Split</th>
              <th className="py-1.5 pr-3 font-semibold">Images</th>
              {boxes && <th className="py-1.5 pr-3 font-semibold">Boxes</th>}
              {boxes && <th className="py-1.5 font-semibold">Images with no boxes</th>}
            </tr>
          </thead>
          <tbody>
            {Object.entries(check.splits).map(([k, v]) => (
              <tr key={k} className="border-t border-line">
                <td className="py-1.5 pr-3">{SPLIT_NAME[k] ?? k}</td>
                <td className="py-1.5 pr-3 tabular-nums">{v.images}</td>
                {boxes && <td className="py-1.5 pr-3 tabular-nums">{v.boxes}</td>}
                {boxes && <td className="py-1.5 tabular-nums">{v.empty}</td>}
              </tr>
            ))}
          </tbody>
        </table>
        {!check.splits.test && <p className="mt-2 text-sm text-mute">No test split: scores will use the validation images.</p>}
      </div>
      <div>
        <h3 className="mb-2 font-semibold">Class balance ({boxes ? "boxes in the training images" : "training images per class"})</h3>
        <HBars label={boxes ? "Boxes per class" : "Images per class"} rows={Object.entries(check.classes).map(([k, v]) => ({ key: k, label: k, value: v }))} />
      </div>
    </div>
  );
}

function Warnings({ check, lic }: { check?: DatasetCheck; lic?: LicenseClass }) {
  const list = [...(check?.warnings ?? [])];
  if (lic === "red") list.push("non-commercial license: models trained on it can't be used in a product");
  if (lic === "grey") list.push("license unknown: check it before using models trained on it in a product");
  if (!list.length && !check?.ignored_categories.length) return check ? <Notice>No problems found.</Notice> : null;
  return (
    <div className="grid gap-2">
      {list.map((w) => (
        <Notice key={w} tone="warn">
          {w[0].toUpperCase() + w.slice(1)}.
        </Notice>
      ))}
      {check?.ignored_categories.length ? (
        <p className="text-sm text-mute">
          Left out (no boxes): {check.ignored_categories.join(", ")}. Roboflow exports add an empty parent category like this.
        </p>
      ) : null}
    </div>
  );
}

function Preview({ ds, splits }: { ds: Dataset; splits: string[] }) {
  const [split, setSplit] = useState(splits[0] ?? "train");
  const [label, setLabel] = useState("");
  const [pages, setPages] = useState(1);
  const q = useQuery({
    queryKey: ["samples", ds.id, split, label, pages],
    queryFn: async () => {
      const first = await api.samples(ds.id, split, 0, label || undefined);
      const rest = await Promise.all(Array.from({ length: pages - 1 }, (_, i) => api.samples(ds.id, split, (i + 1) * 12, label || undefined)));
      return { ...first, images: [...first.images, ...rest.flatMap((r) => r.images)] };
    },
    placeholderData: (prev) => prev,
  });
  const classes = q.data?.classes ?? [];
  const color = (l: string) => SERIES[classes.indexOf(l)] ?? "var(--box-ok)";
  return (
    <Card title="Sample images">
      <div className="mb-3 flex flex-wrap gap-3">
        <div className="w-44">
          <Label htmlFor="pv-split">Split</Label>
          <select id="pv-split" className={inputClass} value={split} onChange={(e) => (setSplit(e.target.value), setPages(1))}>
            {splits.map((s) => (
              <option key={s} value={s}>
                {SPLIT_NAME[s] ?? s}
              </option>
            ))}
          </select>
        </div>
        <div className="w-52">
          <Label htmlFor="pv-class">Showing images with</Label>
          <select id="pv-class" className={inputClass} value={label} onChange={(e) => (setLabel(e.target.value), setPages(1))}>
            <option value="">any class</option>
            {classes.map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>
        </div>
      </div>
      {q.isPending && <Spinner />}
      <Problems error={q.error} />
      {q.data && (
        <>
          <p className="mb-3 text-sm text-mute">
            {q.data.images.length} of {q.data.total} images
          </p>
          <div className="grid grid-cols-[repeat(auto-fill,minmax(210px,1fr))] gap-3">
            {q.data.images.map((img) => (
              <figure key={img.file}>
                <BoxImage
                  src={urls.datasetImage(ds.id, split, img.file)}
                  width={img.width}
                  height={img.height}
                  boxes={img.boxes}
                  colorFor={(b) => color(b.label)}
                  alt={`${img.file}: ${img.label ?? (img.boxes.map((b) => b.label).join(", ") || "no boxes")}`}
                />
                <figcaption className="mt-1 truncate text-[12px] text-mute" title={img.file}>
                  {img.label ?? (img.boxes.length ? img.boxes.map((b) => b.label).join(", ") : "no boxes")}
                </figcaption>
              </figure>
            ))}
          </div>
          {q.data.images.length < q.data.total && (
            <Button className="mt-3" busy={q.isFetching} onClick={() => setPages((p) => p + 1)}>
              Show more
            </Button>
          )}
        </>
      )}
    </Card>
  );
}

function AddDataset({ onAdded }: { onAdded: (id: string) => void }) {
  const reg = useRegistry();
  const qc = useQueryClient();
  const { project } = useProject();
  const tasks = reg.data?.tasks ?? [];
  const [f, setF] = useState({ id: "", name: "", task: project?.task ?? "detection", path: "", format: "", license: "", lic: "grey" as LicenseClass, source: "", alert: "" });
  const task = tasks.find((t) => t.id === f.task);
  const format = f.format || task?.formats[0] || "COCO JSON";
  const check = useMutation({ mutationFn: () => api.checkFolder(f.path, format) });
  const add = useMutation({
    mutationFn: () => {
      const c = check.data!;
      const entry: Record<string, unknown> = {
        id: f.id.trim(),
        name: f.name.trim() || f.id.trim(),
        task: f.task,
        format,
        size: Object.values(c.splits).reduce((a, s) => a + s.images, 0),
        classes: c.classes,
        split: splitPercent(c.splits),
        license: f.license.trim(),
        lic: f.lic,
        path: f.path.trim(),
      };
      if (f.source.trim()) entry.source = f.source.trim();
      const alert = f.alert.split(",").map((s) => s.trim()).filter(Boolean);
      if (alert.length) entry.alert_classes = alert;
      return api.addEntry("dataset", entry);
    },
    onSuccess: (r) => {
      qc.invalidateQueries({ queryKey: ["registry"] });
      qc.invalidateQueries({ queryKey: ["datasets"] });
      onAdded(String(r.entry.id));
    },
  });
  const set = (k: keyof typeof f) => (e: { target: { value: string } }) => setF({ ...f, [k]: e.target.value });

  return (
    <Card title="Add a dataset">
      <p className="mb-3 text-[15px] text-mute">
        Point at a folder on this machine in COCO JSON layout (train/, valid/, test/ with _annotations.coco.json, as Roboflow exports it).
        Relative paths start from the project folder.
      </p>
      <div className="grid gap-3 sm:grid-cols-2">
        <div className="sm:col-span-2">
          <Label htmlFor="ad-path">Folder</Label>
          <div className="flex gap-2">
            <input id="ad-path" className={inputClass} placeholder="data/my-dataset" value={f.path} onChange={set("path")} />
            <Button onClick={() => check.mutate()} busy={check.isPending} disabled={!f.path.trim()}>
              Check folder
            </Button>
          </div>
        </div>
      </div>
      <div className="mt-3 grid gap-3">
        <Problems error={check.error} />
        {check.data && (
          <>
            <FileStats check={check.data} />
            <Warnings check={check.data} />
          </>
        )}
      </div>
      {check.data && (
        <div className="mt-4 grid gap-3 sm:grid-cols-2">
          <div>
            <Label htmlFor="ad-id">Id (letters, numbers, - and _)</Label>
            <input id="ad-id" className={inputClass} value={f.id} onChange={set("id")} placeholder="my-dataset" />
          </div>
          <div>
            <Label htmlFor="ad-name">Name</Label>
            <input id="ad-name" className={inputClass} value={f.name} onChange={set("name")} />
          </div>
          <div>
            <Label htmlFor="ad-task">Task</Label>
            <select id="ad-task" className={inputClass} value={f.task} onChange={set("task")}>
              {tasks.map((t) => (
                <option key={t.id} value={t.id}>
                  {t.name}
                </option>
              ))}
            </select>
          </div>
          <div>
            <Label htmlFor="ad-format">Format</Label>
            <select id="ad-format" className={inputClass} value={f.format || task?.formats[0]} onChange={set("format")}>
              {(task?.formats ?? []).map((x) => (
                <option key={x}>{x}</option>
              ))}
            </select>
          </div>
          <div>
            <Label htmlFor="ad-license">License (as the source states it)</Label>
            <input id="ad-license" className={inputClass} value={f.license} onChange={set("license")} placeholder="CC BY 4.0" />
          </div>
          <div>
            <Label htmlFor="ad-lic">License class</Label>
            <select id="ad-lic" className={inputClass} value={f.lic} onChange={set("lic")}>
              <option value="green">Commercial-safe (e.g. CC BY, CC0, MIT, Apache)</option>
              <option value="grey">Unknown: not checked yet</option>
              <option value="yellow">Copyleft or custom terms</option>
              <option value="red">Non-commercial (e.g. CC BY-NC)</option>
            </select>
          </div>
          <div>
            <Label htmlFor="ad-source">Where it came from (optional)</Label>
            <input id="ad-source" className={inputClass} value={f.source} onChange={set("source")} placeholder="https://…" />
          </div>
          <div>
            <Label htmlFor="ad-alert">Classes that raise a video alert (optional, comma-separated)</Label>
            <input id="ad-alert" className={inputClass} value={f.alert} onChange={set("alert")} placeholder={Object.keys(check.data.classes).join(", ")} />
          </div>
          <div className="sm:col-span-2">
            <Problems error={add.error} />
            {add.isSuccess && <Notice>Added to registry/datasets.json.</Notice>}
            <Button variant="primary" className="mt-2" busy={add.isPending} disabled={!f.id.trim() || !f.license.trim()} onClick={() => add.mutate()}>
              <FolderPlus className="size-4" aria-hidden /> Add dataset
            </Button>
          </div>
        </div>
      )}
    </Card>
  );
}

export default function Data() {
  const datasets = useDatasets();
  const reg = useRegistry();
  const { project } = useProject();
  const [params, setParams] = useSearchParams();
  const [adding, setAdding] = useState(false);
  // The merge panel: closed, a new merge, or a rebuild of a merged dataset (its recipe).
  const [merging, setMerging] = useState<{ initial?: MergeRecipe } | null>(null);
  const all = datasets.data ?? [];
  const ordered = project ? [...all.filter((d) => d.task === project.task), ...all.filter((d) => d.task !== project.task)] : all;
  const ds = all.find((d) => d.id === params.get("ds")) ?? all.find((d) => d.id === project?.dataset) ?? ordered[0];
  const check = useQuery({ queryKey: ["check", ds?.id], queryFn: () => api.checkDataset(ds!.id), enabled: Boolean(ds?.available), retry: false });
  const taskName = (id: string) => reg.data?.tasks.find((t) => t.id === id)?.name ?? id;
  const recipe = useQuery({
    queryKey: ["recipe", ds?.id, ds?.size],
    queryFn: () => api.datasetRecipe(ds!.id),
    enabled: Boolean(ds?.available),
    retry: false,
  });

  return (
    <>
      <PageHead
        title="Data"
        sub="What's in each dataset's files: splits, class balance, automatic warnings and a preview of the boxes."
        actions={
          <div className="flex flex-wrap gap-2">
            <Button onClick={() => (setMerging(merging ? null : {}), setAdding(false))}>
              <Combine className="size-4" aria-hidden /> {merging ? "Close" : "Merge datasets"}
            </Button>
            <Button onClick={() => (setAdding((a) => !a), setMerging(null))}>
              <FolderPlus className="size-4" aria-hidden /> {adding ? "Close" : "Add a dataset"}
            </Button>
          </div>
        }
      />
      {datasets.isPending && <Spinner />}
      <div className="grid gap-4 lg:grid-cols-[280px_minmax(0,1fr)]">
        <nav aria-label="Datasets" className="grid content-start gap-2">
          {ordered.map((d) => (
            <button
              key={d.id}
              type="button"
              onClick={() => setParams({ ds: d.id })}
              aria-current={d.id === ds?.id ? "true" : undefined}
              className={cn(
                "rounded-xl border bg-panel p-3 text-left hover:border-mute",
                d.id === ds?.id ? "border-acc ring-1 ring-acc" : "border-line",
              )}
            >
              <div className="font-semibold">{d.name}</div>
              <div className="mt-1 flex flex-wrap items-center gap-1.5 text-[13px] text-mute">
                {taskName(d.task)} · {d.available ? <Badge tone="ok">Files here</Badge> : <Badge>No files here</Badge>}
              </div>
            </button>
          ))}
        </nav>

        <div className="grid min-w-0 content-start gap-4">
          {adding && <AddDataset onAdded={(id) => (setParams({ ds: id }), setAdding(false))} />}
          {merging && (
            <MergeDatasets
              key={merging.initial?.id ?? "new"}
              initial={merging.initial}
              onBuilt={(id) => (setParams({ ds: id }), setMerging(null))}
            />
          )}
          {ds && (
            <Card title={ds.name} action={<LicenseBadge lic={ds.lic} text={ds.license} />}>
              <dl className="grid gap-x-6 gap-y-1.5 text-[15px] sm:grid-cols-[auto_1fr]">
                <dt className="text-mute">Task</dt>
                <dd>{taskName(ds.task)}</dd>
                <dt className="text-mute">Format</dt>
                <dd>{ds.format}</dd>
                <dt className="text-mute">Folder</dt>
                <dd className="font-mono text-[13px] break-all">{ds.path ?? "–"}</dd>
                {ds.source && (
                  <>
                    <dt className="text-mute">Source</dt>
                    <dd className="break-all">{ds.source}</dd>
                  </>
                )}
                {ds.alert_classes && (
                  <>
                    <dt className="text-mute">Video alerts for</dt>
                    <dd>{ds.alert_classes.join(", ")}</dd>
                  </>
                )}
                {recipe.data && (
                  <>
                    <dt className="text-mute">Built from</dt>
                    <dd>
                      {recipe.data.sources.map((x) => x.dataset ?? x.path).join(", ")}
                      {(recipe.data.result as { built?: string } | undefined)?.built ? ` · ${(recipe.data.result as { built: string }).built.replace("T", " ")}` : ""}
                    </dd>
                  </>
                )}
              </dl>
              {ds.available && (
                <div className="mt-3 flex flex-wrap gap-2">
                  <a
                    className="inline-flex min-h-9 items-center gap-2 rounded-lg border border-line bg-panel px-3 text-sm font-semibold hover:border-mute"
                    href={urls.datasetZip(ds.id)}
                    download
                  >
                    <Download className="size-4" aria-hidden /> Download .zip (COCO JSON)
                  </a>
                  {recipe.data && (
                    <Button
                      size="sm"
                      onClick={() => {
                        const { result: _, ...r } = recipe.data!;
                        setMerging({ initial: r as MergeRecipe });
                        setAdding(false);
                      }}
                    >
                      <Combine className="size-4" aria-hidden /> Rebuild or change
                    </Button>
                  )}
                </div>
              )}
              <div className="mt-4 grid gap-4">
                {!ds.available && (
                  <Notice>
                    This dataset's files aren't on this machine{ds.path ? ` (looked in ${ds.path})` : ""}. The registry lists it as an example
                    {ds.size ? ` of ${ds.size} examples` : ""}; download its files or add your own dataset.
                  </Notice>
                )}
                {check.isPending && ds.available && <Spinner label="Reading the files" />}
                <Problems error={check.error} />
                {check.data && <FileStats check={check.data} />}
                <Warnings check={check.data} lic={ds.lic} />
              </div>
            </Card>
          )}
          {ds?.available && check.data && <Preview key={ds.id} ds={ds} splits={Object.keys(check.data.splits)} />}
        </div>
      </div>
    </>
  );
}
