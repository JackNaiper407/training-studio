import {
  BarChart3,
  Cpu,
  Database,
  GitCompareArrows,
  ListChecks,
  PackageOpen,
  Play,
  Puzzle,
  Sparkles,
  Waypoints,
} from "lucide-react";
import { NavLink, Outlet } from "react-router";
import { useCompute, useHealth, useProject } from "@/lib/queries";
import { cn, inputClass, Notice } from "./ui";

const NAV = [
  { to: "/data", label: "Data", icon: Database, ready: false },
  { to: "/train", label: "Train", icon: Play, ready: true },
  { to: "/runs", label: "Runs", icon: ListChecks, ready: true },
  { to: "/evaluate", label: "Evaluate", icon: BarChart3, ready: false },
  { to: "/compare", label: "Compare", icon: GitCompareArrows, ready: false },
  { to: "/try", label: "Try it", icon: Sparkles, ready: false },
  { to: "/export", label: "Export", icon: PackageOpen, ready: false },
  null,
  { to: "/compute", label: "Compute", icon: Cpu, ready: false },
  { to: "/registry", label: "Plug-in registry", icon: Puzzle, ready: false },
];

function ComputePill() {
  const { data } = useCompute();
  const local = data?.find((c) => c.this_machine);
  if (!local) return null;
  const busy = local.state === "busy";
  const hw = local.hardware;
  const device = hw?.accelerator ?? (hw ? "CPU only" : local.gpu);
  return (
    <span className="inline-flex items-center gap-2 text-sm text-mute" title={hw?.cpu}>
      <span className={cn("inline-block size-2.5 rounded-full", busy ? "animate-pulse bg-acc" : "bg-ok")} aria-hidden />
      {local.name} · {device} · {busy ? `training${local.queued ? `, ${local.queued} waiting` : ""}` : "idle"}
    </span>
  );
}

export default function Layout() {
  const { projects, project, setProjectId } = useProject();
  const health = useHealth();

  return (
    <div className="grid min-h-full grid-cols-1 md:grid-cols-[220px_minmax(0,1fr)]">
      <aside className="flex flex-row items-center gap-1 overflow-x-auto bg-side p-2 text-side-ink md:flex-col md:items-stretch md:px-3 md:py-[18px]">
        <div className="flex shrink-0 items-center gap-2.5 px-2 text-[19px] font-extrabold text-white md:pb-4">
          <Waypoints className="size-6 text-[#ff5fae]" aria-hidden />
          Training Studio
        </div>
        <nav className="flex flex-row gap-0.5 md:flex-col" aria-label="Sections">
          {NAV.map((item, i) =>
            item === null ? (
              <hr key={i} className="mx-1 my-2 hidden border-[#2c4654] md:block" />
            ) : (
              <NavLink
                key={item.to}
                to={item.to}
                className={({ isActive }) =>
                  cn(
                    "flex min-h-11 shrink-0 items-center gap-2.5 rounded-lg p-2.5 whitespace-nowrap text-side-ink hover:bg-[#1f3744]",
                    isActive && "bg-[#bfe3ee] font-semibold text-[#13242e] hover:bg-[#bfe3ee]",
                    !item.ready && "opacity-60",
                  )
                }
              >
                <item.icon className="size-[18px]" aria-hidden />
                <span>{item.label}</span>
                {!item.ready && <span className="ml-auto hidden text-[11px] tracking-wide uppercase md:inline">soon</span>}
              </NavLink>
            ),
          )}
        </nav>
        <div className="mt-auto hidden px-2 pt-3 text-[13px] text-[#9db1ba] md:block">
          Every option comes from the plug-in registry.
        </div>
      </aside>

      <div className="min-w-0">
        <header className="flex flex-wrap items-center gap-3 border-b border-line bg-panel px-[max(2.5vw,16px)] py-3.5">
          <label htmlFor="project" className="text-sm text-mute">
            Project
          </label>
          <select
            id="project"
            className={cn(inputClass, "w-[min(260px,100%)]")}
            value={project?.id ?? ""}
            onChange={(e) => setProjectId(e.target.value)}
          >
            {projects.map((p) => (
              <option key={p.id} value={p.id}>
                {p.name}
              </option>
            ))}
          </select>
          <span className="flex-1" />
          <ComputePill />
        </header>
        <main className="max-w-[1240px] px-[max(2.5vw,16px)] pt-[22px] pb-12">
          {health.isError && (
            <div className="mb-4">
              <Notice tone="bad">
                <b>Can't reach the backend.</b> Start it in a terminal in the project folder with{" "}
                <code className="font-mono">uv run studio serve</code>, then reload this page.
              </Notice>
            </div>
          )}
          <Outlet />
        </main>
      </div>
    </div>
  );
}
