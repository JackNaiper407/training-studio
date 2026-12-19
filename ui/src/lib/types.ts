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
}

export interface Project {
  id: string;
  name: string;
  task: string;
  dataset: string;
}

export interface Registry {
  tasks: Task[];
  plugins: Plugin[];
  models: Model[];
  datasets: Dataset[];
  projects: Project[];
  adapters: unknown[];
  compute: unknown[];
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
}

export interface MetricRow {
  step: number;
  epoch?: number;
  loss?: number;
  eval_loss?: number;
  learning_rate?: number;
  [key: string]: number | undefined;
}
