# Aegis Swarm — Frontend

React + TypeScript + Vite application for scenario selection, MAPPO gym training, PyBullet 3D preview, and the mission hub.

## Setup

```bash
npm install
npm run dev      # http://localhost:5173
npm run build    # production build → dist/
npm run lint
```

Package manager: Bun is supported (`bun install`, `bun dev`) but npm works identically.

## Routes

Hash-based routing (no server-side router required):

| Hash              | View                |
| ----------------- | ------------------- |
| `#/menu`          | Scenario picker     |
| `#/gym/<env-id>`  | Training gym        |
| `#/sim/<env-id>`  | PyBullet 3D preview |
| `#/outcast-virus` | Mission hub         |

## Backend coupling

The dev server proxies `/api` to `http://127.0.0.1:8787`. Start the swarm backend before training or launching 3D sim:

```bash
uv run --project swarm uvicorn swarm.backend:app --host 127.0.0.1 --port 8787
```

See the [root README](../README.md) for full stack instructions.

## Key directories

| Path                 | Purpose                                         |
| -------------------- | ----------------------------------------------- |
| `src/gym/`           | Scenario cards, training UI, battlefield params |
| `src/panels/`        | PyBullet sim panel, composite scene             |
| `src/outcast-virus/` | Mission hub layout (internal path; route `#/outcast-virus`) |
| `src/swarm/`         | Client-side policy loading, minimap helpers     |
| `public/policies/`   | Exported ONNX policies per scenario             |
