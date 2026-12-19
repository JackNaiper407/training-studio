// The only way the UI talks to the backend (CLAUDE.md §3: the UI never does work itself).

import type { Compute, ConfigCheck, MetricRow, Registry, RunView } from "./types";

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
  try {
    res = await fetch(path, {
      method,
      headers: body === undefined ? undefined : { "Content-Type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body),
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

export const api = {
  health: () => request<{ ok: boolean; api_version: number; home: string }>("GET", "/api/health"),
  registry: () => request<Registry>("GET", "/api/registry"),
  datasets: () => request<Registry["datasets"]>("GET", "/api/datasets"),
  compute: () => request<Compute[]>("GET", "/api/compute"),
  checkConfig: (config: RunConfigObject) => request<ConfigCheck>("POST", "/api/config/check", { config }),
  runs: () => request<RunView[]>("GET", "/api/runs"),
  run: (id: string) => request<RunView>("GET", `/api/runs/${encodeURIComponent(id)}`),
  createRun: (config: RunConfigObject) => request<RunView>("POST", "/api/runs", { config }),
  stopRun: (id: string, force = false) =>
    request<RunView>("POST", `/api/runs/${encodeURIComponent(id)}/stop${force ? "?force=true" : ""}`),
  resumeRun: (id: string) => request<RunView>("POST", `/api/runs/${encodeURIComponent(id)}/resume`),
  metrics: (id: string, since = 0) =>
    request<{ rows: MetricRow[]; next: number }>("GET", `/api/runs/${encodeURIComponent(id)}/metrics?since=${since}`),
  logs: (id: string, tail = 300) =>
    request<{ lines: string[] }>("GET", `/api/runs/${encodeURIComponent(id)}/logs?tail=${tail}`),
};

export function eventsUrl(id: string) {
  return `/api/runs/${encodeURIComponent(id)}/events`;
}
