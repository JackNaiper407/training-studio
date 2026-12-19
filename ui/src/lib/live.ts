// Live progress for one run: Server-Sent Events from /api/runs/{id}/events while it's queued or running,
// plain requests for metrics and logs once it has ended.

import { useQuery, useQueryClient } from "@tanstack/react-query";
import { useEffect, useState } from "react";
import { api, eventsUrl } from "./api";
import type { MetricRow, RunView } from "./types";

const MAX_LOG_LINES = 2000;

export function useRunLive(id: string, active: boolean) {
  const qc = useQueryClient();
  const [rows, setRows] = useState<MetricRow[]>([]);
  const [lines, setLines] = useState<string[]>([]);
  const [connected, setConnected] = useState(false);

  useEffect(() => {
    if (!active) return;
    const es = new EventSource(eventsUrl(id));
    // The server sends everything again from the start on each connection (also after an automatic
    // reconnect), so start from empty lists every time it opens.
    es.onopen = () => {
      setRows([]);
      setLines([]);
      setConnected(true);
    };
    es.onerror = () => setConnected(false);
    es.addEventListener("status", (e) => {
      const snap = JSON.parse((e as MessageEvent).data) as Partial<RunView>;
      qc.setQueryData<RunView>(["run", id], (old) => (old ? { ...old, ...snap } : old));
    });
    es.addEventListener("metrics", (e) => {
      const more = JSON.parse((e as MessageEvent).data) as MetricRow[];
      setRows((r) => [...r, ...more]);
    });
    es.addEventListener("log", (e) => {
      const more = JSON.parse((e as MessageEvent).data) as string[];
      setLines((l) => [...l, ...more].slice(-MAX_LOG_LINES));
    });
    es.addEventListener("end", () => {
      es.close();
      setConnected(false);
      qc.invalidateQueries({ queryKey: ["run", id] });
      qc.invalidateQueries({ queryKey: ["runs"] });
      qc.invalidateQueries({ queryKey: ["compute"] });
    });
    return () => {
      es.close();
      setConnected(false);
    };
  }, [id, active, qc]);

  const metrics = useQuery({ queryKey: ["metrics", id], queryFn: () => api.metrics(id), enabled: !active });
  const logs = useQuery({ queryKey: ["logs", id], queryFn: () => api.logs(id, 400), enabled: !active });

  return {
    rows: !active && metrics.data ? metrics.data.rows : rows,
    lines: !active && logs.data ? logs.data.lines : lines,
    connected,
  };
}
