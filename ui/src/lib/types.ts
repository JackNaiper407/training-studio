// Shapes of the backend's JSON (studio/backend/app.py). Registry entries keep the registry's short keys.

export type LicenseClass = "green" | "grey" | "yellow" | "red";
export type Preset = "fast" | "balanced" | "accurate";
export type SettingValue = number | string | boolean;

export interface Task {
  id: string;
  name: string;
  formats: string[];
  metrics: string[];
  kind: string;
}

export interface Setting {
  k: string; // key
  l: string; // label
  t: "number" | "select" | "bool" | "text";
  d: SettingValue; // default
  o?: SettingValue[]; // options
  min?: number;
  max?: number;
  step?: number;
  p?: Partial<Record<Preset, SettingValue>>;
  tasks?: string[];
  adv?: number | boolean;
  help?: string;
}

export interface Plugin {
  id: string;
  name: string;
  license: string;
  tasks: string[];
  settings: Setting[];
  impl?: string;
}

export interface Model {
  id: string;
  name: string;
  ref: string;
  task: string;
  plugin: string;
  source?: string;
  lic: LicenseClass;
  license: string;
  params?: number;
  vram?: number;
  speed?: number;
  acc?: number;
  pre?: string;
}

export interface Dataset {
  id: string;
  name: string;
  task: string;
  format: string;
  size?: number;
  classes?: Record<string, number>;
  split?: number[];
  license: string;
  lic: LicenseClass;
  source?: string;
  path?: string;
  alert_classes?: string[];
  available?: boolean;
  /** Frames saved from false alarms (Try it), which a training can add as hard negatives. */
  hard_negatives?: HardNegatives | null;
}

export interface Project {
  id: string;
  name: string;
  task: string;
  dataset: string;
}

export interface Adapter {
  id: string;
  name: string;
  auto: boolean;
  impl?: string;
  fields: Setting[];
}

export interface ComputeEntry {
  id: string;
  name: string;
  adapter: string;
  gpu: string;
  vram: number;
  speed: number;
  cost: number;
  note?: string;
  manual?: boolean;
  config?: Record<string, SettingValue>;
}

export interface Registry {
  tasks: Task[];
  plugins: Plugin[];
  models: Model[];
  datasets: Dataset[];
  projects: Project[];
  adapters: Adapter[];
  compute: ComputeEntry[];
  gpus: Record<string, [number, number, number]>;
}

export interface Hardware {
  device: string;
  accelerator: string | null;
  accelerator_memory_gb: number | null;
  cpu: string;
  cpu_cores: number;
  ram_gb: number;
  os: string;
  python: string;
  torch: string;
  note?: string;
}

export interface Compute {
  id: string;
  name: string;
  adapter: { id: string; name: string; auto: boolean } | null;
  config?: Record<string, SettingValue>;
  gpu: string;
  vram: number;
  speed: number;
  cost: number;
  note?: string;
  manual: boolean;
  can_run_jobs: boolean;
  this_machine: boolean;
  hardware: Hardware | null;
  problem: string | null;
  running: { job: number; kind: string; run_id: string }[];
  queued: number;
  state: "idle" | "busy" | "unavailable";
}

export interface Estimate {
  train_images: number | null;
  epochs: number;
  steps: number | null;
  seconds: number | null;
  time: string;
  basis: string;
  cost_usd: number | null;
  device: string;
  memory: { needed_gb: number | null; available_gb: number | null; where: string; fits: boolean | null };
  license: { class: LicenseClass; description: string; export_needs_confirmation: boolean };
}

export interface ConfigCheck {
  ok: true;
  task: string;
  model: { id?: string; name?: string; ref: string; plugin: string; license: string; license_class: LicenseClass };
  plugin: string;
  dataset: { id?: string; name?: string; path?: string; format: string; license: string; license_class: LicenseClass };
  compute: string;
  preset: Preset;
  settings: Record<string, SettingValue>;
  subset: number | null;
  classes?: string[] | null;
  extra_train?: { path: string; name?: string; license?: string; lic?: string }[];
  license_class: LicenseClass;
  license: string;
  warnings: string[];
  estimate: Estimate;
  config_yaml: string;
}

export type RunStatus = "queued" | "running" | "stopping" | "finished" | "stopped" | "failed" | "cancelled" | string;

export interface Progress {
  phase?: string;
  step?: number | null;
  total_steps?: number | null;
  epoch?: number;
  epochs?: number;
  percent?: number | null;
  eta_seconds?: number | null;
  seconds_per_step?: number | null;
  eval_loss?: number;
  updated?: number;
  message?: string; // e.g. "on Kaggle, session 2" or "waiting for a Kaggle GPU"
}

export interface RunView {
  id: string;
  name: string;
  status: RunStatus;
  note: string | null;
  created: string | null;
  started: string | null;
  finished: string | null;
  seconds: number | null;
  task: string | null;
  /** What Try it accepts for this run's task ("image", "video"); empty when Try it and Evaluate's mistakes can't run it. */
  try_media?: ("image" | "video")[];
  alert_settings?: AlertSettings | null;
  /** The run folder (for "Train more from this model"). */
  path?: string;
  /** The run whose trained model this run began from, if any. */
  start_from?: string | null;
  model: { id?: string; ref?: string; name?: string; plugin?: string; license?: string } | null;
  dataset: { id?: string; name?: string; path?: string; license?: string } | null;
  compute: string | null;
  device: { type: string; name: string; memory_gb: number | null } | null;
  license_class: LicenseClass | null;
  license: string | null;
  export_needs_confirmation: boolean;
  preset: Preset | null;
  settings: Record<string, SettingValue> | null;
  subset: number | null;
  classes?: string[] | null;
  extra_train?: { path: string; name?: string; license?: string; lic?: string }[];
  progress: Progress | null;
  eval: Record<string, number> | null;
  eval_split: string | null;
  error: string | null;
  can_stop: boolean;
  can_resume: boolean;
  folder: string;
  // detail only
  config_yaml?: string;
  warnings?: string[];
  train?: Record<string, unknown>;
  evaluation?: {
    metrics: Record<string, number>;
    per_class?: Record<string, Record<string, number>>;
  };
  jobs?: { id: number; kind: string; status: string; created: string; started: string | null; finished: string | null }[];
  exports?: { format: string; folder: string; created: string | null; license_class: LicenseClass | null }[];
}

// ---------------------------------------------------------------- Data screen
export interface DatasetCheck {
  id?: string;
  path: string;
  format?: string;
  /** boxes / empty only for detection formats; classification splits have images and classes. */
  splits: Record<string, { images: number; boxes?: number; empty?: number; classes?: Record<string, number> }>;
  classes: Record<string, number>;
  ignored_categories: string[];
  warnings: string[];
}

export interface Box {
  label: string;
  box: [number, number, number, number]; // x1, y1, x2, y2 in pixels
  score?: number;
  outcome?: Outcome;
}

export interface Samples {
  split: string;
  total: number;
  offset: number;
  classes: string[];
  images: { file: string; width: number | null; height: number | null; boxes: Box[]; label?: string }[];
}

// ---------------------------------------------------------------- Evaluate screen
export type Outcome = "ok" | "wrong_class" | "missed" | "false_alarm";

export interface AnalysisImage {
  file: string;
  width: number;
  height: number;
  truth: Box[];
  predicted: Box[];
  missed: number;
  false_alarm: number;
  wrong_class: number;
  mistakes: number;
}

export interface Analysis {
  task?: "detection";
  split: string;
  conf_threshold: number;
  iou_threshold: number;
  labels: string[];
  matrix: { rows: string[]; cols: string[]; counts: number[][] };
  totals: { images: number; images_with_mistakes: number; boxes: number; missed: number; false_alarm: number; wrong_class: number };
  created: string;
  images: AnalysisImage[];
}

/** A guess of an image classifier: a class name and its score (0-1). */
export interface Guess {
  label: string;
  score: number;
}

export interface ClassAnalysisImage {
  file: string;
  truth: string;
  predicted: string;
  score: number;
  truth_score: number;
  correct: boolean;
  top: Guess[];
}

/** analysis.json of a classification run: rows = true class, cols = predicted class. */
export interface ClassAnalysis {
  task: "classification";
  split: string;
  labels: string[];
  matrix: { rows: string[]; cols: string[]; counts: number[][] };
  totals: { images: number; wrong: number };
  created: string;
  images: ClassAnalysisImage[];
}

export type AnyAnalysis = Analysis | ClassAnalysis;

// ---------------------------------------------------------------- jobs (export, predict, analyze)
export interface Segment {
  start: number;
  end: number;
  start_time: string;
  end_time: string;
  duration: number;
  peak_score: number;
  /** Alerts only (newer results): the classes seen during the alert, most hits first. */
  classes?: { label: string; hits: number; peak_score: number }[];
}

export interface ClassifiedImage {
  file: string;
  width: number;
  height: number;
  label: string;
  score: number;
  alert: boolean;
  top: Guess[];
}

export type PredictResult = DetectResult | ClassifyResult;

export interface ClassifyResult {
  what: "classes";
  summary: { model?: string; alert_classes?: string[] | null; images: ClassifiedImage[] };
}

/** Video alert settings: an alert needs `min_hits` of the last `window` checked frames with a box scoring at least
 *  `threshold`. */
export interface AlertSettings {
  threshold: number;
  min_hits: number;
  window: number;
}

export type Verdict = "correct" | "false_alarm";

export interface TimeRange {
  start: number;
  end: number;
}

export interface HardNegatives {
  path: string;
  name: string;
  license: string;
  lic: LicenseClass;
  images: number;
  alerts: number;
}

/** What has been checked on one video prediction (Try it). Alert keys are their start times, "26.46". */
export interface Feedback {
  alerts: Record<string, Verdict>;
  missed: TimeRange[];
  dataset: string;
  unchecked: number;
  hard_negatives: HardNegatives | null;
  frames_added: Record<string, number>;
  test_video: TestVideo | null;
}

export interface TestVideo {
  id: string;
  name: string;
  video: string;
  duration: number;
  reference: TimeRange[];
}

export interface VideoTestTotal {
  videos: number;
  hours: number;
  alerts: number;
  false_alarms: number;
  false_alarms_per_hour: number | null;
  reference: number;
  caught: number;
  missed: number;
  caught_share: number | null;
}

export interface VideoTestRow extends VideoTestTotal, AlertSettings {}

export interface VideoTestResult {
  created: string;
  alert_classes: string[];
  saved_threshold: number;
  current: {
    settings: AlertSettings;
    total: VideoTestTotal;
    videos: {
      id: string;
      name: string;
      duration: number;
      alerts: number;
      false_alarms: number;
      reference: number;
      caught: number;
      missed: number;
      alert_ranges: Segment[];
      reference_ranges: TimeRange[];
    }[];
  };
  sweep: VideoTestRow[];
  recommended: (VideoTestRow & { reason: string }) | null;
}

export interface VideoTestView {
  result: VideoTestResult | null;
  tests: number;
  test_minutes: number;
  job: Job | null;
  dataset: string | null;
  alert_settings: AlertSettings | null;
}

/** Merging datasets (Data screen): a recipe and its preview. A mapping value is a class of the new dataset,
 *  "remove" (drop the boxes, keep the image) or "skip" (leave images with it out). */
export interface MergeSource {
  dataset?: string;
  path?: string;
  name?: string;
  mapping: Record<string, string>;
}

export interface MergeRecipe {
  id: string;
  name: string;
  classes: string[];
  sources: MergeSource[];
  split: "keep";
  alert_classes?: string[] | null;
}

export interface MergeSplit {
  images: number;
  boxes: Record<string, number>;
  empty: number;
  skipped: number;
}

export interface MergePreview {
  classes: string[];
  sources: {
    index: number;
    label: string;
    license: string;
    lic: LicenseClass;
    classes: Record<string, number>;
    mapping: Record<string, string>;
    suggested: string[];
    splits: Record<string, number>;
    goes_to: Record<string, string>;
  }[];
  splits: Record<string, MergeSplit>;
  license: string;
  lic: LicenseClass;
  warnings: string[];
  problems: string[];
  rebuild: boolean;
}

/** One checked video frame from a prediction's <name>-detections.jsonl (boxes in video pixels: x1, y1, x2, y2). */
export interface CheckedFrame {
  frame: number;
  time: number;
  detections: { label: string; score: number; box: number[] }[];
}

export interface DetectResult {
  what: "images" | "video";
  summary: {
    threshold?: number;
    alert_classes?: string[] | null;
    images?: { file: string; annotated: string; width: number; height: number; alert: boolean; detections: { label: string; score: number; box: number[] }[] }[];
    input?: string;
    video?: { fps: number; frames: number; duration: number; duration_time: string; width: number; height: number };
    settings?: { threshold: number; checks_per_second: number; check_every_frames?: number; frames_checked: number; window: number; min_hits: number };
    alerts?: Segment[];
    per_class?: Record<string, Segment[]>;
    files?: { video: string; detections: string };
  };
}

export interface Job {
  id: number;
  kind: string;
  status: string;
  run_id: string;
  created: string;
  started: string | null;
  ended: string | null;
  error: string | null;
  args: Record<string, unknown>;
  log?: string[];
  last_line?: string | null;
  input?: { name: string; media: "image" | "video"; size: number; file: string };
  conf?: number | null;
  result?: PredictResult | { folder: string; meta: Record<string, unknown> } | null;
}

export interface ExportInfo {
  run: string;
  status: string;
  task: string;
  formats: string[];
  license_class: LicenseClass;
  license: string;
  needs_confirmation: boolean;
  license_note: string | null;
  exports: { format: string; folder: string; created: string | null; license_class: LicenseClass | null; check?: string }[];
  jobs: Job[];
  cli: Record<string, string>;
}

// ---------------------------------------------------------------- Compare screen
export interface CompareResult {
  runs: {
    id: string;
    name: string;
    status: string;
    model: RunView["model"];
    dataset: RunView["dataset"];
    eval: Record<string, number> | null;
    eval_split: string | null;
    settings: Record<string, SettingValue> | null;
    subset: number | null;
    classes?: string[] | null;
    extra_train?: { path: string; name?: string; license?: string; lic?: string }[];
    start_from?: string | null;
    preset: string | null;
    seconds: number | null;
    license_class: LicenseClass | null;
  }[];
  metrics: string[];
  differs: string[];
  note: string | null;
}

export interface MetricRow {
  step: number;
  epoch?: number;
  loss?: number;
  eval_loss?: number;
  learning_rate?: number;
  [key: string]: number | undefined;
}
