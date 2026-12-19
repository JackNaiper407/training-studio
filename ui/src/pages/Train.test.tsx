// The Train screen against a fake backend: the form comes from the registry, and Start sends the config.

import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ProjectContext } from "@/lib/queries";
import Train from "./Train";

const registry = {
  tasks: [{ id: "detection", name: "Object detection", formats: [], metrics: ["mAP50"], kind: "vision" }],
  plugins: [
    {
      id: "hf",
      name: "Hugging Face",
      license: "Apache-2.0",
      tasks: ["detection"],
      impl: "studio.plugins.frameworks.hf:HuggingFace",
      settings: [
        { k: "epochs", l: "Epochs", t: "number", d: 40, p: { fast: 15, balanced: 40, accurate: 80 } },
        { k: "fp16", l: "Mixed precision", t: "bool", d: true, adv: 1 },
      ],
    },
    { id: "ultra", name: "Ultralytics", license: "AGPL-3.0", tasks: ["detection"], settings: [{ k: "mosaic", l: "Mosaic", t: "bool", d: true }] },
  ],
  models: [
    { id: "rtdetr18", name: "RT-DETRv2 r18", ref: "PekingU/rtdetr_v2_r18vd", task: "detection", plugin: "hf", source: "Recommended", lic: "green", license: "Apache-2.0" },
    { id: "yolo", name: "YOLO", ref: "yolo11n", task: "detection", plugin: "ultra", lic: "yellow", license: "AGPL-3.0" },
  ],
  datasets: [{ id: "smoking", name: "Smoking", task: "detection", format: "COCO JSON", license: "CC BY 4.0", lic: "green", path: "data/smoking" }],
  projects: [{ id: "p1", name: "Smoking detection", task: "detection", dataset: "smoking" }],
  adapters: [],
  compute: [],
};
const compute = [
  { id: "local", name: "This machine", gpu: "No GPU", vram: 0, speed: 1, cost: 0, manual: false, can_run_jobs: true, this_machine: true, hardware: null, problem: null, running: [], queued: 0, state: "idle", adapter: null },
  { id: "kaggle", name: "Kaggle", gpu: "T4", vram: 16, speed: 0.35, cost: 0, manual: false, can_run_jobs: false, this_machine: false, hardware: null, problem: "not yet", running: [], queued: 0, state: "unavailable", adapter: null },
];
const check = {
  ok: true,
  warnings: [],
  license_class: "green",
  config_yaml: "task: detection\n",
  estimate: {
    train_images: 896, epochs: 40, steps: 9000, seconds: 3600, time: "about 1 h", basis: "a rough guess", cost_usd: 0, device: "cpu",
    memory: { needed_gb: 4, available_gb: 24, where: "system memory", fits: true },
    license: { class: "green", description: "Commercial-safe", export_needs_confirmation: false },
  },
};

const posted: { url: string; body: unknown }[] = [];

function reply(data: unknown, status = 200) {
  return Promise.resolve(new Response(JSON.stringify(data), { status, headers: { "Content-Type": "application/json" } }));
}

beforeEach(() => {
  posted.length = 0;
  vi.stubGlobal("fetch", (url: string, init?: RequestInit) => {
    if (init?.method === "POST") posted.push({ url, body: JSON.parse(String(init.body)) });
    if (url === "/api/registry") return reply(registry);
    if (url === "/api/datasets") return reply(registry.datasets.map((d) => ({ ...d, available: true })));
    if (url === "/api/compute") return reply(compute);
    if (url === "/api/config/check") return reply(check);
    if (url === "/api/runs") return reply({ id: "new-run-1" }, 201);
    return reply({ detail: { message: "not found" } }, 404);
  });
});
afterEach(() => vi.unstubAllGlobals());

function renderTrain() {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={qc}>
      <ProjectContext.Provider value={{ projects: registry.projects, project: registry.projects[0], setProjectId: () => {} }}>
        <MemoryRouter initialEntries={["/train"]}>
          <Routes>
            <Route path="/train" element={<Train />} />
            <Route path="/runs/:id" element={<p>run page</p>} />
          </Routes>
        </MemoryRouter>
      </ProjectContext.Provider>
    </QueryClientProvider>,
  );
}

describe("Train screen", () => {
  it("builds the form from the registry and starts a run", async () => {
    renderTrain();
    // The plug-in's basic setting is shown with the preset's value; the advanced one is hidden.
    const epochsInput = await screen.findByLabelText("Epochs");
    expect(epochsInput).toHaveValue(40);
    expect(screen.queryByLabelText("Mixed precision")).not.toBeInTheDocument();
    // The recommended, trainable, commercial-safe model is picked; the plug-in without code is marked.
    expect(screen.getByRole("radio", { name: /RT-DETRv2 r18/ })).toBeChecked();
    expect(screen.getByText("Can't train yet")).toBeInTheDocument();
    // Compute that can't run jobs can't be picked.
    expect(screen.getByRole("radio", { name: /Kaggle/ })).toBeDisabled();

    fireEvent.click(screen.getByRole("radio", { name: /Fast/ }));
    await waitFor(() => expect(screen.getByLabelText("Epochs")).toHaveValue(15));
    fireEvent.change(screen.getByLabelText("Epochs"), { target: { value: "3" } });

    expect(await screen.findByText("about 1 h")).toBeInTheDocument();
    const start = screen.getByRole("button", { name: /Start training/ });
    await waitFor(() => expect(start).toBeEnabled());
    fireEvent.click(start);

    expect(await screen.findByText("run page")).toBeInTheDocument();
    const run = posted.find((p) => p.url === "/api/runs");
    expect(run?.body).toEqual({
      config: { task: "detection", model: "rtdetr18", dataset: "smoking", compute: "local", preset: "fast", settings: { epochs: 3 }, project: "p1" },
    });
  });

  it("won't start with a model whose plug-in can't train yet", async () => {
    renderTrain();
    fireEvent.click(await screen.findByRole("radio", { name: /YOLO/ }));
    expect(await screen.findByText(/Ultralytics can't train yet/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /Start training/ })).toBeDisabled();
  });
});
