import { useEffect, useMemo, useState } from "react";
import { Navigate, Route, Routes } from "react-router";
import Layout from "./components/Layout";
import { ProjectContext, useRegistry } from "./lib/queries";
import RunDetail from "./pages/RunDetail";
import Runs from "./pages/Runs";
import Soon from "./pages/Soon";
import Train from "./pages/Train";

const PROJECT_KEY = "studio.project";

function useProjectState() {
  const reg = useRegistry();
  const projects = useMemo(() => reg.data?.projects ?? [], [reg.data]);
  const [projectId, setProjectId] = useState<string | null>(() => localStorage.getItem(PROJECT_KEY));
  useEffect(() => {
    if (projectId) localStorage.setItem(PROJECT_KEY, projectId);
  }, [projectId]);
  const project = projects.find((p) => p.id === projectId) ?? projects[0] ?? null;
  return { projects, project, setProjectId };
}

export default function App() {
  const state = useProjectState();
  return (
    <ProjectContext.Provider value={state}>
      <Routes>
        <Route element={<Layout />}>
          <Route index element={<Navigate to="/runs" replace />} />
          <Route path="train" element={<Train />} />
          <Route path="runs" element={<Runs />} />
          <Route path="runs/:id" element={<RunDetail />} />
          <Route path="data" element={<Soon title="Data" what="Dataset stats, class balance, split, license and warnings." />} />
          <Route path="evaluate" element={<Soon title="Evaluate" what="Scores per class, confusion matrix and a gallery of mistakes." />} />
          <Route path="compare" element={<Soon title="Compare" what="Runs side by side, with the settings that differ highlighted." />} />
          <Route path="try" element={<Soon title="Try it" what="Run a trained model on your own image or video." />} />
          <Route path="export" element={<Soon title="Export" what="Export a trained model (ONNX first), with a license check." />} />
          <Route path="compute" element={<Soon title="Compute" what="This machine and other compute backends." />} />
          <Route path="registry" element={<Soon title="Plug-in registry" what="Tasks, plug-ins, models and backends, and adding new ones." />} />
          <Route path="*" element={<Navigate to="/runs" replace />} />
        </Route>
      </Routes>
    </ProjectContext.Provider>
  );
}
