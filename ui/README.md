# ui

The app's screens: React + TypeScript (Vite), Tailwind CSS, TanStack Query, ECharts,
React Router. They talk to the backend only through its API (`/api/...`), so the same
build works in the browser now and inside the Tauri desktop shell later (build Step 7).

| Command | What it does |
|---|---|
| `npm install` | install the dependencies (once, and after `package.json` changes) |
| `npm run build` | type-check and build into `dist/`, which `uv run studio serve` serves |
| `npm run dev` | development server on http://localhost:5173 with live reload; forwards `/api` to the backend on 127.0.0.1:8765 (start it with `uv run studio serve`) |
| `npm test` | unit tests (Vitest, no browser or backend needed) |
| `npm run typecheck` | type-check only |

Layout:

```
src/
  main.tsx, App.tsx     entry point and routes
  index.css             Tailwind and the prototype's colours (light and dark)
  lib/
    api.ts              every backend call; ApiError carries the backend's list of problems
    types.ts            shapes of the backend's JSON
    settings.ts         Train screen logic: settings per task, presets, building the run config
    live.ts             live progress of a run (Server-Sent Events)
    queries.ts          shared queries (registry, compute, runs) and the current project
    format.ts           display helpers
  components/           layout (sidebar, project switcher), small UI pieces, loss chart
  pages/                one file per screen
```

Rules (CLAUDE.md): no hard-coded lists of models, tasks or backends (they come from the
registry through the API), no credentials in the UI, and no CDNs or web fonts (the desktop
app has to work offline).
