// Small charts and pictures shared by the Data, Evaluate, Compare and Try it screens. Plain HTML/SVG:
// every value is also written as text, so nothing depends on colour alone.

import { useState, type ReactNode } from "react";
import type { Box, Outcome } from "@/lib/types";
import { cn } from "./ui";

/** One horizontal bar per row, one hue (magnitude). Values are written at the end of each bar. */
export function HBars({
  rows,
  max,
  format = (v) => String(v),
  label,
}: {
  rows: { key: string; label: ReactNode; value: number | null }[];
  max?: number;
  format?: (v: number) => string;
  label: string;
}) {
  const top = max ?? Math.max(1, ...rows.map((r) => r.value ?? 0));
  return (
    <ul className="grid gap-2" aria-label={label}>
      {rows.map((r) => (
        <li key={r.key} className="grid grid-cols-[minmax(90px,160px)_1fr] items-center gap-3">
          <span className="truncate text-[15px]" title={typeof r.label === "string" ? r.label : r.key}>
            {r.label}
          </span>
          <span className="flex items-center gap-2" title={`${r.key}: ${r.value == null ? "–" : format(r.value)}`}>
            <span className="h-3.5 min-w-0 flex-1 rounded-r-[4px] bg-unk-bg">
              <span
                className="block h-full rounded-r-[4px] bg-seq"
                style={{ width: `${r.value == null ? 0 : Math.max(0.5, (100 * r.value) / top)}%` }}
              />
            </span>
            <span className="w-16 text-right text-sm tabular-nums">{r.value == null ? "–" : format(r.value)}</span>
          </span>
        </li>
      ))}
    </ul>
  );
}

export const SERIES = ["var(--series-1)", "var(--series-2)", "var(--series-3)", "var(--series-4)"];

/** Grouped bars: one group per metric, one bar per series (at most four series). With a legend. */
export function GroupedBars({
  groups,
  series,
  format,
}: {
  groups: { key: string; values: (number | null)[] }[];
  series: string[];
  format: (v: number) => string;
}) {
  return (
    <div>
      <ul className="mb-3 flex flex-wrap gap-x-5 gap-y-1 text-sm" aria-label="Legend">
        {series.map((s, i) => (
          <li key={s} className="flex items-center gap-2">
            <span className="inline-block size-3 rounded-sm" style={{ background: SERIES[i] }} aria-hidden />
            {s}
          </li>
        ))}
      </ul>
      <div className="grid gap-4">
        {groups.map((g) => {
          const top = Math.max(1e-9, ...g.values.map((v) => v ?? 0));
          const scale = top <= 1 ? 1 : top;
          return (
            <figure key={g.key}>
              <figcaption className="mb-1 text-sm font-semibold">{g.key}</figcaption>
              <div className="grid gap-[2px]">
                {g.values.map((v, i) => (
                  <div key={series[i]} className="flex items-center gap-2" title={`${series[i]}: ${v == null ? "–" : format(v)}`}>
                    <span className="h-4 min-w-0 flex-1">
                      <span
                        className="block h-full rounded-r-[4px]"
                        style={{ width: `${v == null ? 0 : Math.max(0.5, (100 * v) / scale)}%`, background: SERIES[i] }}
                      />
                    </span>
                    <span className="w-14 text-right text-sm tabular-nums">{v == null ? "–" : format(v)}</span>
                  </div>
                ))}
              </div>
            </figure>
          );
        })}
      </div>
    </div>
  );
}

/** Confusion matrix as a table: rows = truth, columns = prediction; cell shade = share of the row. */
export function ConfusionMatrix({ rows, cols, counts }: { rows: string[]; cols: string[]; counts: number[][] }) {
  const pretty = (s: string) => (s === "background" ? "nothing there" : s === "missed" ? "found nothing" : s);
  return (
    <div className="overflow-x-auto">
      <table className="border-separate border-spacing-[2px] text-[15px]">
        <caption className="mb-2 text-left text-sm text-mute">
          Rows: what is really in the image. Columns: what the model said. The diagonal is right; the rest are mistakes.
        </caption>
        <thead>
          <tr>
            <th className="p-2 text-left text-sm font-semibold text-mute">truth ↓ · model →</th>
            {cols.map((c) => (
              <th key={c} scope="col" className="p-2 text-sm font-semibold">
                {pretty(c)}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((r, i) => {
            const total = counts[i].reduce((a, b) => a + b, 0);
            return (
              <tr key={r}>
                <th scope="row" className="p-2 text-left text-sm font-semibold">
                  {pretty(r)}
                </th>
                {counts[i].map((n, j) => {
                  const right = i === j && r === cols[j]; // detection's extra row/column (nothing there / found nothing) differ
                  const share = total ? n / total : 0;
                  return (
                    <td
                      key={cols[j]}
                      className={cn("min-w-20 rounded-md p-2 text-center tabular-nums", right && "font-bold", n === 0 && "text-mute")}
                      style={{
                        background: n ? `color-mix(in oklab, var(--seq) ${Math.round(12 + 70 * share)}%, var(--panel))` : "var(--unk-bg)",
                        color: share > 0.55 ? "white" : undefined,
                      }}
                      title={`${pretty(r)} → ${pretty(cols[j])}: ${n}${total ? ` (${Math.round(100 * share)}% of this row)` : ""}`}
                    >
                      {n}
                    </td>
                  );
                })}
              </tr>
            );
          })}
        </tbody>
      </table>
    </div>
  );
}

const OUTCOME: Record<Outcome, { color: string; text: string; dash?: string }> = {
  ok: { color: "var(--box-ok)", text: "right" },
  wrong_class: { color: "var(--box-bad)", text: "wrong class" },
  false_alarm: { color: "var(--box-bad)", text: "false alarm" },
  missed: { color: "var(--box-miss)", text: "missed", dash: "6 4" },
};

/** An image with boxes drawn over it, scaled with the image. Truth boxes are dashed when `dashTruth`. */
export function BoxImage({
  src,
  width,
  height,
  boxes,
  alt,
  className,
  colorFor,
}: {
  src: string;
  width?: number | null;
  height?: number | null;
  boxes: (Box & { kind?: "truth" | "pred" })[];
  alt: string;
  className?: string;
  colorFor?: (b: Box) => string;
}) {
  const [size, setSize] = useState<{ w: number; h: number } | null>(width && height ? { w: width, h: height } : null);
  const fs = size ? Math.max(10, Math.round(Math.min(size.w, size.h) / 28)) : 12;
  return (
    <div className={cn("relative overflow-hidden rounded-lg bg-unk-bg", className)}>
      <img
        src={src}
        alt={alt}
        loading="lazy"
        className="block h-auto w-full"
        onLoad={(e) => !size && setSize({ w: e.currentTarget.naturalWidth, h: e.currentTarget.naturalHeight })}
      />
      {size && (
        <svg className="pointer-events-none absolute inset-0 size-full" viewBox={`0 0 ${size.w} ${size.h}`} preserveAspectRatio="none" aria-hidden>
          {boxes.map((b, i) => {
            const o = b.outcome ? OUTCOME[b.outcome] : null;
            const color = colorFor ? colorFor(b) : (o?.color ?? "var(--box-ok)");
            const [x1, y1, x2, y2] = b.box;
            const text = `${b.label}${b.score != null ? ` ${b.score.toFixed(2)}` : ""}${o && b.outcome !== "ok" ? ` · ${o.text}` : ""}`;
            const below = y1 < fs * 1.6;
            return (
              <g key={i}>
                <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} fill="none" stroke={color} strokeWidth={2.5} strokeDasharray={b.kind === "truth" ? o?.dash ?? "6 4" : undefined} vectorEffect="non-scaling-stroke" />
                <rect x={x1} y={below ? y2 : y1 - fs * 1.4} width={text.length * fs * 0.58 + fs * 0.6} height={fs * 1.4} fill={color} />
                <text x={x1 + fs * 0.3} y={below ? y2 + fs * 1.05 : y1 - fs * 0.35} fontSize={fs} fill="white" fontFamily="system-ui, sans-serif" fontWeight={600}>
                  {text}
                </text>
              </g>
            );
          })}
        </svg>
      )}
    </div>
  );
}

/** Legend for BoxImage outcome colours. */
export function OutcomeLegend() {
  return (
    <ul className="flex flex-wrap gap-x-5 gap-y-1 text-sm" aria-label="Box colours">
      <li className="flex items-center gap-2">
        <span className="inline-block size-3 rounded-sm border-2" style={{ borderColor: "var(--box-ok)" }} aria-hidden /> right
      </li>
      <li className="flex items-center gap-2">
        <span className="inline-block size-3 rounded-sm border-2" style={{ borderColor: "var(--box-bad)" }} aria-hidden /> wrong class or false
        alarm
      </li>
      <li className="flex items-center gap-2">
        <span className="inline-block size-3 rounded-sm border-2 border-dashed" style={{ borderColor: "var(--box-miss)" }} aria-hidden /> missed
        (dashed: what was really there)
      </li>
    </ul>
  );
}
