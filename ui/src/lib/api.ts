// The only way the UI talks to the backend (CLAUDE.md §3: the UI never does work itself).

import type {
  AlertSettings,
  AnyAnalysis,
  CompareResult,
  Compute,
  ConfigCheck,
  DatasetCheck,
  ExportInfo,
  Feedback,
  HardNegatives,
  Job,
  MergePreview,
  MergeRecipe,
  MetricRow,
  Registry,
  RunView,
  Samples,
  TestVideo,
  TimeRange,
  Verdict,
  VideoTestView,
} from "./types";

/** An API error with the backend's message and, for invalid configs, its list of problems. */
export class ApiError extends Error {
  status: number;
  problems: string[];
  constructor(status: number, message: string, problems: string[] = []) {
    super(message);
    this.status = status;
    this.problems = problems;
  }
}

async function request<T>(method: string, path: string, body?: unknown): Promise<T> {
  let res: Response;
  const form = body instanceof FormData;
  try {
    res = await fetch(path, {
      method,
      headers: body === undefined || form ? undefined : { "Content-Type": "application/json" },
      body: body === undefined ? undefined : form ? body : JSON.stringify(body),
    });
  } catch {
    throw new ApiError(0, "Can't reach the backend. Start it with: uv run studio serve");
  }
  const text = await res.text();
  let data: unknown = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = text;
  }
  if (!res.ok) {
    // FastAPI puts our {message, problems} under "detail"; validation errors are a list there.
    const detail = (data as { detail?: unknown })?.detail ?? data;
    if (detail && typeof detail === "object" && !Array.isArray(detail)) {
      const d = detail as { message?: string; problems?: string[] };
      throw new ApiError(res.status, d.message ?? `Request failed (${res.status})`, d.problems ?? []);
    }
    if (Array.isArray(detail)) {
      const problems = detail.map((e: { loc?: unknown[]; msg?: string }) => `${(e.loc ?? []).join(".")}: ${e.msg}`);
      throw new ApiError(res.status, "The request was rejected", problems);
    }
    throw new ApiError(res.status, typeof detail === "string" && detail ? detail : `Request failed (${res.status})`);
  }
  return data as T;
}

export type RunConfigObject = Record<string, unknown>;

/** POST, then save the response as a file (e.g. the Colab notebook). Errors are thrown like request()'s. */
async function download(path: string, body: unknown, fallbackName: string): Promise<string> {
  let res: Response;
  try {
    res = await fetch(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  } catch {
    throw new ApiError(0, "Can't reach the backend. Start it with: uv run studio serve");
  }
  if (!res.ok) {
    const data = await res.json().catch(() => null);
    const d = (data?.detail ?? {}) as { message?: string; problems?: string[] };
    throw new ApiError(res.status, d.message ?? `Request failed (${res.status})`, d.problems ?? []);
  }
  const name = /filename="([^"]+)"/.exec(res.headers.get("Content-Disposition") ?? "")?.[1] ?? fallbackName;
  const url = URL.createObjectURL(await res.blob());
  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
  return name;
}

export const api = {
  health: () => request<{ ok: boolean; api_version: number; home: string }>("GET", "/api/health"),
  registry: () => request<Registry>("GET", "/api/registry"),
  datasets: () => request<Registry["datasets"]>("GET", "/api/datasets"),
  compute: () => request<Compute[]>("GET", "/api/compute"),
  checkConfig: (config: RunConfigObject) => request<ConfigCheck>("POST", "/api/config/check", { config }),
  runs: () => request<RunView[]>("GET", "/api/runs"),
  run: (id: string) => request<RunView>("GET", `/api/runs/${encodeURIComponent(id)}`),
  createRun: (config: RunConfigObject) => request<RunView>("POST", "/api/runs", { config }),
  colabNotebook: (config: RunConfigObject) => download("/api/colab", { config }, "training.ipynb"),
  importRun: (file: File) => {
    const body = new FormData();
    body.append("file", file);
    return request<RunView>("POST", "/api/runs/import", body);
  },
  stopRun: (id: string, force = false) =>
    request<RunView>("POST", `/api/runs/${encodeURIComponent(id)}/stop${force ? "?force=true" : ""}`),
  resumeRun: (id: string) => request<RunView>("POST", `/api/runs/${encodeURIComponent(id)}/resume`),
  metrics: (id: string, since = 0) =>
    request<{ rows: MetricRow[]; next: number }>("GET", `/api/runs/${encodeURIComponent(id)}/metrics?since=${since}`),
  logs: (id: string, tail = 300) =>
    request<{ lines: string[] }>("GET", `/api/runs/${encodeURIComponent(id)}/logs?tail=${tail}`),

  // Data
  checkDataset: (id: string) => request<DatasetCheck>("GET", `/api/datasets/${encodeURIComponent(id)}/check`),
  checkFolder: (path: string, format?: string) => request<DatasetCheck>("POST", "/api/data/check", { path, format }),
  samples: (id: string, split: string, offset = 0, label?: string) =>
    request<Samples>(
      "GET",
      `/api/datasets/${encodeURIComponent(id)}/samples?${q({ split, offset, limit: 12, label })}`,
    ),
  mergePreview: (recipe: MergeRecipe) => request<MergePreview>("POST", "/api/datasets/merge/preview", { recipe }),
  merge: (recipe: MergeRecipe) => request<{ id: string; size: number; linked: number; copied: number }>("POST", "/api/datasets/merge", { recipe }),
  datasetRecipe: (id: string) => request<MergeRecipe & { result?: unknown }>("GET", `/api/datasets/${encodeURIComponent(id)}/recipe`),
  addEntry: (kind: string, entry: Record<string, unknown>) =>
    request<{ kind: string; file: string; entry: Record<string, unknown> }>("POST", `/api/registry/${kind}`, entry),

  // Evaluate / Compare
  analysis: (id: string) => request<AnyAnalysis>("GET", `/api/runs/${encodeURIComponent(id)}/analysis`),
  startAnalysis: (id: string) => request<Job>("POST", `/api/runs/${encodeURIComponent(id)}/analysis`),
  compare: (ids: string[]) => request<CompareResult>("GET", `/api/compare?${q({ ids: ids.join(",") })}`),

  // Try it / Export / jobs
  predict: (id: string, file: File, conf?: number) => {
    const body = new FormData();
    body.append("file", file);
    if (conf !== undefined) body.append("conf", String(conf)); // none: the model's own alert settings
    return request<Job>("POST", `/api/runs/${encodeURIComponent(id)}/predict`, body);
  },
  predictions: (id: string) => request<Job[]>("GET", `/api/runs/${encodeURIComponent(id)}/predictions`),
  job: (id: number) => request<Job>("GET", `/api/jobs/${id}`),
  jobs: (runId: string, kind: string) => request<Job[]>("GET", `/api/jobs?${q({ run_id: runId, kind })}`),
  stopJob: (id: number) => request<Job>("POST", `/api/jobs/${id}/stop`),
  // Checking video alerts (Try it) and the video test (Evaluate)
  feedback: (job: number) => request<Feedback>("GET", `/api/jobs/${job}/feedback`),
  setVerdict: (job: number, start: number, verdict: Verdict | null) =>
    request<Feedback>("PUT", `/api/jobs/${job}/feedback/alert`, { start, verdict }),
  setMissed: (job: number, missed: TimeRange[]) => request<Feedback>("PUT", `/api/jobs/${job}/feedback/missed`, { missed }),
  makeTestVideo: (job: number) => request<TestVideo>("POST", `/api/jobs/${job}/test-video`, {}),
  videoTests: (dataset: string) => request<TestVideo[]>("GET", `/api/video-tests/${encodeURIComponent(dataset)}`),
  deleteTestVideo: (dataset: string, id: string) =>
    request<{ removed: string }>("DELETE", `/api/video-tests/${encodeURIComponent(dataset)}/${encodeURIComponent(id)}`),
  hardNegatives: (dataset: string) =>
    request<HardNegatives | { images: 0 }>("GET", `/api/hard-negatives/${encodeURIComponent(dataset)}`),
  videoTest: (id: string) => request<VideoTestView>("GET", `/api/runs/${encodeURIComponent(id)}/video-test`),
  startVideoTest: (id: string) => request<Job>("POST", `/api/runs/${encodeURIComponent(id)}/video-test`),
  setAlertSettings: (id: string, s: AlertSettings) =>
    request<{ alert_settings: AlertSettings }>("PUT", `/api/runs/${encodeURIComponent(id)}/alert-settings`, s),
  exportInfo: (id: string) => request<ExportInfo>("GET", `/api/runs/${encodeURIComponent(id)}/export`),
  exportRun: (id: string, format: string, acceptLicense: boolean) =>
    request<Job>("POST", `/api/runs/${encodeURIComponent(id)}/export`, { format, accept_license: acceptLicense }),
};

function q(params: Record<string, string | number | undefined>) {
  const s = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) if (v !== undefined && v !== "") s.set(k, String(v));
  return s.toString();
}

/** URLs the browser loads directly (images, videos, downloads). */
export const urls = {
  datasetImage: (id: string, split: string, file: string) =>
    `/api/datasets/${encodeURIComponent(id)}/image?${q({ split, file })}`,
  runImage: (id: string, split: string, file: string) => `/api/runs/${encodeURIComponent(id)}/image?${q({ split, file })}`,
  jobFile: (job: number, name: string) => `/api/jobs/${job}/files/${name.split("/").map(encodeURIComponent).join("/")}`,
  datasetZip: (id: string) => `/api/datasets/${encodeURIComponent(id)}/download`,
  exportZip: (id: string, format: string) => `/api/runs/${encodeURIComponent(id)}/exports/${encodeURIComponent(format)}/download`,
};

export function eventsUrl(id: string) {
  return `/api/runs/${encodeURIComponent(id)}/events`;
}
