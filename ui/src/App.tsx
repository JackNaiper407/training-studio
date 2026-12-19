import { useEffect, useMemo, useState } from "react";
import { Navigate, Route, Routes } from "react-router";
import Layout from "./components/Layout";
import { ProjectContext, useRegistry } from "./lib/queries";
import Compare from "./pages/Compare";
import Compute from "./pages/Compute";
import Data from "./pages/Data";
import Evaluate from "./pages/Evaluate";
import Export from "./pages/Export";
import RegistryPage from "./pages/RegistryPage";
import RunDetail from "./pages/RunDetail";
import Runs from "./pages/Runs";
import Train from "./pages/Train";
import TryIt from "./pages/TryIt";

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
          <Route path="data" element={<Data />} />
          <Route path="evaluate" element={<Evaluate />} />
          <Route path="compare" element={<Compare />} />
          <Route path="try" element={<TryIt />} />
          <Route path="export" element={<Export />} />
          <Route path="compute" element={<Compute />} />
          <Route path="registry" element={<RegistryPage />} />
          <Route path="*" element={<Navigate to="/runs" replace />} />
        </Route>
      </Routes>
    </ProjectContext.Provider>
  );
}
