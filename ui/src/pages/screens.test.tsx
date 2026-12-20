// Step 5b/6 screens: their pure helpers, and the registry, Evaluate and Try it screens against a fake backend.

import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import type { ReactNode } from "react";
import { MemoryRouter } from "react-router";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ConfusionMatrix } from "@/components/viz";
import { ProjectContext } from "@/lib/queries";
import type { CompareResult, MergeRecipe } from "@/lib/types";
import { compareRows } from "./Compare";
import { splitPercent } from "./Data";
import Evaluate, { VideoTest } from "./Evaluate";
import { explicitRecipe, parseClasses } from "./MergeDatasets";
import RegistryPage from "./RegistryPage";
import Runs from "./Runs";
import TryIt, { alertClasses, clock, frameAt, parseClock, parseFrames, Timeline, timecode } from "./TryIt";

const registry = {
  tasks: [{ id: "detection", name: "Object detection", formats: ["COCO JSON"], metrics: ["mAP50", "Recall"], kind: "vision" }],
  plugins: [{ id: "hf", name: "Hugging Face", license: "Apache-2.0", tasks: ["detection"], impl: "x:Y", settings: [] }],
  models: [{ id: "rtdetr18", name: "RT-DETRv2 r18", ref: "PekingU/rtdetr_v2_r18vd", task: "detection", plugin: "hf", lic: "green", license: "Apache-2.0" }],
  datasets: [],
  projects: [{ id: "p1", name: "Smoking", task: "detection", dataset: "smoking" }],
  adapters: [{ id: "local", name: "This machine", auto: true, impl: "a:B", fields: [] }],
  compute: [],
  gpus: {},
};
const run = {
  id: "r1", name: "quick", status: "finished", task: "detection", try_media: ["image", "video"], eval: { mAP50: 0.665, Recall: 0.573 }, eval_split: "test",
  finished: "2026-12-19T19:00:00", started: "2026-12-19T17:00:00", model: { id: "rtdetr18" }, dataset: { id: "smoking" },
  evaluation: { metrics: { mAP50: 0.665, Recall: 0.573 }, per_class: { cigarette: { Precision: 0.75, Recall: 0.72, boxes: 57 } } },
};
const analysis = {
  split: "test", conf_threshold: 0.5, iou_threshold: 0.5, labels: ["cigarette"], created: "",
  matrix: { rows: ["cigarette", "background"], cols: ["cigarette", "missed"], counts: [[41, 16], [14, 0]] },
  totals: { images: 2, images_with_mistakes: 1, boxes: 57, missed: 16, false_alarm: 14, wrong_class: 0 },
  images: [
    { file: "bad.jpg", width: 100, height: 80, missed: 1, false_alarm: 1, wrong_class: 0, mistakes: 2,
      truth: [{ label: "cigarette", box: [1, 1, 10, 10], outcome: "missed" }], predicted: [{ label: "cigarette", score: 0.6, box: [50, 50, 60, 60], outcome: "false_alarm" }] },
    { file: "good.jpg", width: 100, height: 80, missed: 0, false_alarm: 0, wrong_class: 0, mistakes: 0, truth: [], predicted: [] },
  ],
};

// A classification run (Step 6): folder-per-class data, class answers instead of boxes.
const crun = {
  id: "c1", name: "colours", status: "finished", task: "classification", try_media: ["image"], eval: { Accuracy: 0.9 }, eval_split: "test",
  finished: "2026-12-19T19:00:00", started: "2026-12-19T18:00:00", model: { id: "vit" }, dataset: { id: "colours" },
  evaluation: { metrics: { Accuracy: 0.9 }, per_class: { red: { Precision: 1, Recall: 0.5, F1: 0.67, images: 2 }, blue: { Precision: 0.67, Recall: 1, F1: 0.8, images: 2 } } },
};
const classAnalysis = {
  task: "classification", split: "test", labels: ["blue", "red"], created: "",
  matrix: { rows: ["blue", "red"], cols: ["blue", "red"], counts: [[2, 0], [1, 1]] },
  totals: { images: 4, wrong: 1 },
  images: [
    { file: "red/r1.jpg", truth: "red", predicted: "blue", score: 0.8, truth_score: 0.2, correct: false, top: [{ label: "blue", score: 0.8 }, { label: "red", score: 0.2 }] },
    { file: "red/r0.jpg", truth: "red", predicted: "red", score: 0.9, truth_score: 0.9, correct: true, top: [{ label: "red", score: 0.9 }] },
  ],
};
const classJob = {
  id: 9, kind: "predict", status: "finished", run_id: "c1", created: "2026-12-19T20:00:00", started: null, ended: null, error: null, args: {},
  input: { name: "photo.jpg", media: "image", size: 1000, file: "input/photo.jpg" }, conf: 0.5,
  result: { what: "classes", summary: { images: [{ file: "photo.jpg", width: 10, height: 10, label: "red", score: 0.91, alert: false, top: [{ label: "red", score: 0.91 }, { label: "blue", score: 0.09 }] }] } },
};

const posted: { url: string; body: unknown }[] = [];
let hasAnalysis = true;

function reply(data: unknown, status = 200) {
  return Promise.resolve(new Response(JSON.stringify(data), { status, headers: { "Content-Type": "application/json" } }));
}

const vtRow = (threshold: number, min_hits: number, fa: number, caught: number) => ({
  threshold, min_hits, window: 10, videos: 1, hours: 0.25, alerts: fa + caught, false_alarms: fa,
  false_alarms_per_hour: fa * 4, reference: 2, caught, missed: 2 - caught, caught_share: caught / 2,
});
const videoTestView = {
  tests: 1, test_minutes: 15, job: null, dataset: "smoking", alert_settings: null,
  result: {
    created: "2026-12-20T10:00:00", alert_classes: ["cigarette", "smoking"], saved_threshold: 0.3,
    current: {
      settings: { threshold: 0.5, min_hits: 5, window: 10 },
      total: vtRow(0.5, 5, 6, 2),
      videos: [{ id: "robbery", name: "A Simple Robbery", duration: 900, alerts: 8, false_alarms: 6, reference: 2, caught: 2, missed: 0,
                 alert_ranges: [], reference_ranges: [] }],
    },
    sweep: [vtRow(0.5, 5, 6, 2), vtRow(0.7, 7, 1, 2), vtRow(0.9, 9, 0, 0)],
    recommended: { ...vtRow(0.7, 7, 1, 2), reason: "5 fewer false alarms and still catches 2 of 2 real moments (now: 2)" },
  },
};

beforeEach(() => {
  posted.length = 0;
  hasAnalysis = true;
  vi.stubGlobal("fetch", (url: string, init?: RequestInit) => {
    const body = init?.body instanceof FormData ? init.body : init?.body ? JSON.parse(String(init.body)) : undefined;
    if (init?.method === "POST" || init?.method === "PUT") posted.push({ url, body });
    if (url === "/api/registry") return reply(registry);
    if (url === "/api/runs") return reply([run, crun]);
    if (url === "/api/runs/import") return reply({ ...run, id: "imported-1" }, 201);
    if (url === "/api/runs/r1") return reply(run);
    if (url === "/api/runs/r1/video-test") return reply(videoTestView);
    if (url === "/api/runs/r1/alert-settings") return reply({ alert_settings: body });
    if (url === "/api/runs/c1") return reply(crun);
    if (url === "/api/runs/c1/analysis") return reply(classAnalysis);
    if (url === "/api/runs/c1/predictions") return reply([classJob]);
    if (url.startsWith("/api/jobs?")) return reply([]);
    if (url === "/api/runs/r1/analysis" && init?.method === "POST") return reply({ id: 7, kind: "analyze", status: "queued" }, 202);
    if (url === "/api/runs/r1/analysis") return hasAnalysis ? reply(analysis) : reply({ detail: { message: "no analysis yet" } }, 404);
    if (url === "/api/registry/model") {
      return body.task === "nope"
        ? reply({ detail: { message: "the new model entry has problems", problems: ["model 'm': unknown task 'nope'"] } }, 422)
        : reply({ kind: "model", file: "models.json", entry: body }, 201);
    }
    return reply({ detail: { message: "not found" } }, 404);
  });
});
afterEach(() => (cleanup(), vi.unstubAllGlobals()));

function wrap(ui: ReactNode, path = "/") {
  const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  const project = registry.projects[0];
  return render(
    <QueryClientProvider client={qc}>
      <ProjectContext.Provider value={{ projects: [project], project, setProjectId: () => {} }}>
        <MemoryRouter initialEntries={[path]}>{ui}</MemoryRouter>
      </ProjectContext.Provider>
    </QueryClientProvider>,
  );
}

describe("helpers", () => {
  it("turns split image counts into percentages that add up to 100", () => {
    expect(splitPercent({ train: { images: 896, boxes: 0, empty: 0 }, valid: { images: 112, boxes: 0, empty: 0 }, test: { images: 110, boxes: 0, empty: 0 } })).toEqual([80, 10, 10]);
    expect(splitPercent({ train: { images: 2, boxes: 0, empty: 0 }, valid: { images: 1, boxes: 0, empty: 0 } })).toEqual([67, 33, 0]);
    const p = splitPercent({ train: { images: 1, boxes: 0, empty: 0 }, valid: { images: 1, boxes: 0, empty: 0 }, test: { images: 1, boxes: 0, empty: 0 } });
    expect(p.reduce((a, b) => a + b, 0)).toBe(100);
  });

  it("lists model, data and every setting for Compare", () => {
    const c: CompareResult = {
      runs: [
        { id: "a", name: "A", status: "finished", model: { id: "rtdetr18" }, dataset: { name: "Smoking" }, eval: null, eval_split: "test", settings: { epochs: 10, imgsz: 512 }, subset: 300, preset: "fast", seconds: 1, license_class: "green" },
        { id: "b", name: "B", status: "finished", model: { id: "rtdetr18" }, dataset: { name: "Smoking" }, eval: null, eval_split: "test", settings: { epochs: 40 }, subset: null, preset: "fast", seconds: 1, license_class: "green" },
      ],
      metrics: [],
      differs: ["epochs", "subset"],
      note: null,
    };
    const rows = compareRows(c, (id) => (id === "rtdetr18" ? "RT-DETRv2 r18" : undefined));
    expect(rows.find((r) => r.key === "model")!.values).toEqual(["RT-DETRv2 r18", "RT-DETRv2 r18"]);
    expect(rows.find((r) => r.key === "subset")!.values).toEqual(["300", "all images"]);
    expect(rows.find((r) => r.key === "imgsz")!.values).toEqual(["512", "–"]);
  });
});

describe("charts", () => {
  it("bolds the diagonal of a classification matrix, including its last class", () => {
    render(<ConfusionMatrix {...classAnalysis.matrix} />);
    const cells = within(screen.getByRole("table")).getAllByRole("cell");
    expect(cells.map((c) => c.className.includes("font-bold"))).toEqual([true, false, false, true]);
  });

  it("writes every confusion-matrix count as text, with plain-language headings", () => {
    render(<ConfusionMatrix {...analysis.matrix} />);
    const table = screen.getByRole("table");
    expect(within(table).getByText("41")).toBeInTheDocument();
    expect(within(table).getByRole("columnheader", { name: "found nothing" })).toBeInTheDocument();
    expect(within(table).getByRole("rowheader", { name: "nothing there" })).toBeInTheDocument();
  });

  it("places video alerts on a timeline and seeks on click", () => {
    const seek = vi.fn();
    render(<Timeline duration={30} onSeek={seek} segments={[{ start: 8, end: 18, start_time: "00:08", end_time: "00:18", duration: 10, peak_score: 0.9 }]} />);
    const seg = screen.getByRole("listitem", { name: "Alert from 00:08 to 00:18" });
    expect(seg.style.left).toMatch(/^26\.6/);
    fireEvent.click(seg);
    expect(seek).toHaveBeenCalledWith(8);
    expect(seek).toHaveBeenCalledTimes(1); // the strip behind it doesn't seek as well
  });

  it("shows a playhead and seeks anywhere on the strip", () => {
    const seek = vi.fn();
    render(<Timeline duration={100} onSeek={seek} current={25} segments={[]} />);
    expect(screen.getByTestId("playhead").style.left).toBe("25%");
    expect(screen.getByText("0:25 / 1:40")).toBeTruthy();
    const strip = screen.getByTestId("timeline-strip");
    strip.getBoundingClientRect = () => ({ left: 0, width: 200, top: 0, height: 36, right: 200, bottom: 36, x: 0, y: 0, toJSON: () => ({}) });
    fireEvent.click(strip, { clientX: 150 });
    expect(seek).toHaveBeenCalledWith(75);
  });

  it("picks the checked frame to draw at a video time", () => {
    const frames = parseFrames(
      ['{"frame": 10, "time": 0.4, "detections": []}', "", '{"frame": 0, "time": 0.0, "detections": []}', '{"frame": 5, "time": 0.2, "detections": []}'].join("\n"),
    );
    expect(frames.map((f) => f.frame)).toEqual([0, 5, 10]);
    expect(frameAt(frames, 0.25, 0.3)).toBe(1); // last check at or before t
    expect(frameAt(frames, 0.4, 0.3)).toBe(2);
    expect(frameAt(frames, 2.0, 0.3)).toBe(-1); // too long since the last check: no boxes
    expect(frameAt([], 1, 0.3)).toBe(-1);
  });

  it("formats clock times", () => {
    expect([clock(0), clock(75.4), clock(818.9), clock(3725)]).toEqual(["0:00", "1:15", "13:38", "1:02:05"]);
  });

  it("names an alert's classes: recorded ones, or overlapping per-class ranges for older results", () => {
    const seg = { start: 10, end: 20, start_time: "", end_time: "", duration: 10, peak_score: 0.9 };
    expect(alertClasses({ ...seg, classes: [{ label: "smoking", hits: 7, peak_score: 0.9 }] })).toEqual([{ label: "smoking", hits: 7 }]);
    const perClass = {
      smoking: [{ ...seg, start: 12, end: 15 }],
      cigarette: [{ ...seg, start: 30, end: 35 }],
      not_smoking: [{ ...seg, start: 11, end: 19 }],
    };
    expect(alertClasses(seg, perClass, ["cigarette", "smoking"])).toEqual([{ label: "smoking", hits: undefined }]);
  });
});

describe("Plug-in registry", () => {
  it("counts entries, and validates new ones through the backend", async () => {
    wrap(<RegistryPage />);
    expect(await screen.findByRole("tab", { name: /1\s*Models/ })).toHaveAttribute("aria-selected", "true");
    expect(screen.getByText("RT-DETRv2 r18")).toBeInTheDocument();

    const box = screen.getByRole("textbox", { name: "New model entry as JSON" });
    fireEvent.change(box, { target: { value: "{ not json" } });
    fireEvent.click(screen.getByRole("button", { name: "Validate and add" }));
    expect(await screen.findByText(/Not valid JSON/)).toBeInTheDocument();
    expect(posted).toHaveLength(0);

    fireEvent.change(box, { target: { value: JSON.stringify({ id: "m", name: "M", ref: "x/y", task: "nope", plugin: "hf", lic: "grey", license: "?" }) } });
    fireEvent.click(screen.getByRole("button", { name: "Validate and add" }));
    expect(await screen.findByText("model 'm': unknown task 'nope'")).toBeInTheDocument();
    expect(posted[0]).toEqual({ url: "/api/registry/model", body: expect.objectContaining({ id: "m", task: "nope" }) });
  });
});

describe("Merge datasets", () => {
  it("reads the class list and writes every mapping down before building", () => {
    expect(parseClasses(" cigarette, smoking ,, cigarette ")).toEqual(["cigarette", "smoking"]);
    const recipe: MergeRecipe = {
      id: "v2", name: "V2", classes: ["cigarette", "smoking"], split: "keep",
      sources: [{ dataset: "a", mapping: { vape: "remove" } }, { path: "data/hn", mapping: {} }],
    };
    const preview = { sources: [{ mapping: { cig: "cigarette", vape: "skip" } }, { mapping: {} }] } as never;
    const out = explicitRecipe(recipe, preview);
    expect(out.sources[0].mapping).toEqual({ cig: "cigarette", vape: "remove" }); // the user's choice wins
    expect(out.sources[1].mapping).toEqual({});
  });
});

describe("Video test", () => {
  it("shows false alarms per hour and applies the suggested alert settings", async () => {
    wrap(<VideoTest run={run as never} />);
    const stat = (label: string) => screen.getAllByText(label)[0].parentElement!; // the stat comes before the table
    await screen.findByText("False alarms per hour");
    expect(within(stat("False alarms per hour")).getByText("24")).toBeInTheDocument(); // 6 false alarms in 15 min
    expect(within(stat("Real moments caught")).getByText("2 of 2")).toBeInTheDocument();
    expect(screen.getByText(/5 fewer false alarms/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole("button", { name: "Use for this model" }));
    await waitFor(() => expect(posted.at(-1)?.url).toBe("/api/runs/r1/alert-settings"));
    expect(posted.at(-1)?.body).toMatchObject({ threshold: 0.7, min_hits: 7, window: 10 });
  });

  it("reads typed times", () => {
    expect([parseClock("1:23"), parseClock("1:23.5"), parseClock("1:02:03"), parseClock("83")]).toEqual([83, 83.5, 3723, 83]);
    expect([parseClock("1:75"), parseClock("abc"), parseClock("")]).toEqual([null, null, null]);
    expect(parseClock("00:26.46")).toBeCloseTo(26.46);
    // "Now" uses the table's format, to the hundredth: two presses in the same second still differ.
    expect([timecode(26.468), timecode(26.9), timecode(0), timecode(3725.2)]).toEqual(["00:26.46", "00:26.90", "00:00.00", "1:02:05.20"]);
    expect(parseClock(timecode(818.92))).toBeCloseTo(818.92);
  });
});

describe("Evaluate", () => {
  it("shows the scores, the confusion matrix and the worst images first", async () => {
    wrap(<Evaluate />, "/evaluate?run=r1");
    expect(await screen.findByText("0.665")).toBeInTheDocument();
    expect(await screen.findByText(/the model missed/)).toBeInTheDocument();
    const figures = await screen.findAllByRole("img");
    expect(figures[0]).toHaveAttribute("alt", "bad.jpg: 1 missed, 1 false alarm");
    expect(figures).toHaveLength(1); // "All mistakes" hides the image that's all right
  });

  it("offers to find the mistakes when there's no analysis yet", async () => {
    hasAnalysis = false;
    wrap(<Evaluate />, "/evaluate?run=r1");
    fireEvent.click(await screen.findByRole("button", { name: /Find the mistakes/ }));
    await waitFor(() => expect(posted.map((p) => p.url)).toContain("/api/runs/r1/analysis"));
  });
});

describe("Runs", () => {
  it("imports a run trained elsewhere from its .zip", async () => {
    wrap(<Runs />, "/runs");
    expect(await screen.findByRole("button", { name: /Import a run/ })).toBeInTheDocument();
    const zip = new File(["PK"], "colab-run.zip", { type: "application/zip" });
    fireEvent.change(screen.getByLabelText("Run archive (.zip)"), { target: { files: [zip] } });
    await waitFor(() => expect(posted.some((x) => x.url === "/api/runs/import")).toBe(true));
    const sent = posted.find((x) => x.url === "/api/runs/import")!.body as FormData;
    expect((sent.get("file") as File).name).toBe("colab-run.zip");
  });
});

describe("classification runs (Step 6)", () => {
  it("Evaluate shows images per class and the wrong answers, most confident first", async () => {
    wrap(<Evaluate />, "/evaluate?run=c1");
    expect(await screen.findByText(/Images per class in the test split: red 2, blue 2/)).toBeInTheDocument();
    expect(await screen.findByText(/got/)).toHaveTextContent("got 3 right and 1 wrong");
    const imgs = await screen.findAllByRole("img");
    expect(imgs).toHaveLength(1); // "Wrong answers" hides the right one
    expect(imgs[0]).toHaveAttribute("alt", "red/r1.jpg: really red, model said blue");
    expect(imgs[0]).toHaveAttribute("src", "/api/runs/c1/image?split=test&file=red%2Fr1.jpg");
  });

  it("Try it takes images only, has no score slider and shows the model's answers", async () => {
    wrap(<TryIt />, "/try?run=c1");
    expect(await screen.findByText(/Drop an image here/)).toBeInTheDocument();
    expect(screen.getByLabelText("Image")).toHaveAttribute("accept", "image/*");
    expect(screen.queryByLabelText(/Minimum score/)).toBeNull();
    expect(await screen.findByText("The model says")).toBeInTheDocument();
    expect(screen.getByRole("img", { name: "photo.jpg: the model says red" })).toHaveAttribute("src", "/api/jobs/9/files/input/photo.jpg");
  });
});
