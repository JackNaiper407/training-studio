// Shared queries, so every screen reads the registry, compute list and runs the same way.

import { useQuery } from "@tanstack/react-query";
import { createContext, useContext } from "react";
import { api } from "./api";
import { ACTIVE } from "./format";
import type { Project } from "./types";

export function useRegistry() {
  return useQuery({ queryKey: ["registry"], queryFn: api.registry, staleTime: 60_000 });
}

export function useDatasets() {
  return useQuery({ queryKey: ["datasets"], queryFn: api.datasets, staleTime: 30_000 });
}

export function useCompute() {
  return useQuery({ queryKey: ["compute"], queryFn: api.compute, refetchInterval: 5_000 });
}

export function useRuns() {
  return useQuery({
    queryKey: ["runs"],
    queryFn: api.runs,
    // Poll quickly only while something is queued or running.
    refetchInterval: (q) => (q.state.data?.some((r) => ACTIVE.has(r.status)) ? 2_000 : 10_000),
  });
}

export function useHealth() {
  return useQuery({ queryKey: ["health"], queryFn: api.health, refetchInterval: 10_000, retry: false });
}

export interface ProjectState {
  projects: Project[];
  project: Project | null;
  setProjectId: (id: string) => void;
}

export const ProjectContext = createContext<ProjectState>({ projects: [], project: null, setProjectId: () => {} });

export function useProject() {
  return useContext(ProjectContext);
}
