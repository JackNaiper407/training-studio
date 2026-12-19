// Training and validation loss by step (ECharts). Only the chart types used are bundled.

import { LineChart } from "echarts/charts";
import { GridComponent, LegendComponent, TooltipComponent } from "echarts/components";
import * as echarts from "echarts/core";
import { SVGRenderer } from "echarts/renderers";
import { useEffect, useMemo, useRef } from "react";
import type { MetricRow } from "@/lib/types";

echarts.use([LineChart, GridComponent, LegendComponent, TooltipComponent, SVGRenderer]);

function cssVar(name: string) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || undefined;
}

export function lossSeries(rows: MetricRow[]) {
  const train: [number, number][] = [];
  const val: [number, number][] = [];
  for (const r of rows) {
    if (typeof r.loss === "number") train.push([r.step, r.loss]);
    if (typeof r.eval_loss === "number") val.push([r.step, r.eval_loss]);
  }
  return { train, val };
}

export default function LossChart({ rows, height = 260 }: { rows: MetricRow[]; height?: number }) {
  const el = useRef<HTMLDivElement>(null);
  const chart = useRef<echarts.ECharts | null>(null);
  const { train, val } = useMemo(() => lossSeries(rows), [rows]);

  useEffect(() => {
    if (!el.current) return;
    const c = echarts.init(el.current, undefined, { renderer: "svg" });
    chart.current = c;
    const ro = new ResizeObserver(() => c.resize());
    ro.observe(el.current);
    return () => {
      ro.disconnect();
      c.dispose();
      chart.current = null;
    };
  }, []);

  useEffect(() => {
    const ink = cssVar("--mute");
    const line = cssVar("--line");
    // Loss usually falls by 10–100x, so a log scale keeps the later epochs readable.
    const all = [...train, ...val].map((p) => p[1]);
    const useLog = all.length > 1 && Math.min(...all) > 0 && Math.max(...all) / Math.min(...all) > 20;
    chart.current?.setOption(
      {
        animation: false,
        grid: { left: 48, right: 16, top: 36, bottom: 32 },
        legend: { top: 0, textStyle: { color: ink } },
        tooltip: { trigger: "axis", valueFormatter: (v: unknown) => (typeof v === "number" ? v.toFixed(3) : String(v)) },
        xAxis: { type: "value", name: "step", nameLocation: "end", min: 0, axisLabel: { color: ink }, splitLine: { show: false } },
        yAxis: {
          type: useLog ? "log" : "value",
          name: useLog ? "loss (log scale)" : "loss",
          axisLabel: { color: ink },
          nameTextStyle: { color: ink },
          splitLine: { lineStyle: { color: line } },
        },
        series: [
          // Dots only when there are few points: a one-point line without a dot is invisible.
          { name: "Training loss", type: "line", data: train, showSymbol: train.length < 30, symbolSize: 6, lineStyle: { width: 2 }, color: "#d6127e" },
          { name: "Validation loss", type: "line", data: val, symbolSize: 7, lineStyle: { width: 2 }, color: "#1f8aa8" },
        ],
      },
      { notMerge: true },
    );
  }, [train, val]);

  return (
    <div className="relative">
      <div ref={el} style={{ height }} aria-label="Loss chart" role="img" />
      {train.length === 0 && val.length === 0 && (
        <p className="absolute inset-0 grid place-items-center text-mute">No loss values yet.</p>
      )}
    </div>
  );
}
