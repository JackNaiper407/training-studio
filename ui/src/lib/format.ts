// Small display helpers, kept pure so they're easy to test.

/** 75 -> "1 min 15 s", 7318 -> "2 h 01 min", 200000 -> "2 days 7 h". */
export function duration(seconds: number | null | undefined): string {
  if (seconds == null || !Number.isFinite(seconds)) return "–";
  const s = Math.max(0, Math.round(seconds));
  if (s < 60) return `${s} s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m} min${s % 60 ? ` ${s % 60} s` : ""}`;
  const h = Math.floor(m / 60);
  if (h < 24) return `${h} h ${String(m % 60).padStart(2, "0")} min`;
  const d = Math.floor(h / 24);
  return `${d} day${d === 1 ? "" : "s"}${h % 24 ? ` ${h % 24} h` : ""}`;
}

/** "2026-12-19T16:53:26" -> "19 Dec, 16:53" (local time, as the backend writes it). */
export function when(iso: string | null | undefined): string {
  if (!iso) return "–";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString(undefined, { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" });
}

/** Scores 0–1 shown with three decimals; anything else as is. */
export function score(v: number | null | undefined): string {
  if (v == null || !Number.isFinite(v)) return "–";
  return v.toFixed(3);
}

export function num(v: number | null | undefined, digits = 2): string {
  if (v == null || !Number.isFinite(v)) return "–";
  return Number.isInteger(v) ? String(v) : v.toFixed(digits);
}

export const STATUS_LABEL: Record<string, string> = {
  queued: "Queued",
  running: "Running",
  stopping: "Stopping",
  finished: "Finished",
  stopped: "Stopped",
  failed: "Failed",
  cancelled: "Cancelled",
};

export const ACTIVE = new Set(["queued", "running", "stopping"]);
