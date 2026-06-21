# Aegis Swarm

**Train, evaluate, and visualize autonomous drone swarms in simulation.**

Aegis Swarm is an end-to-end platform for multi-agent reinforcement learning on cooperative and adversarial drone missions. Train MAPPO policies in the browser, export ONNX actors, and replay missions in a PyBullet 3D battlefield with a live operator dashboard.

**Demo video:** [Watch on YouTube](https://youtu.be/9RgEQcmhwrQ)

---

## What you get

| Capability | Description |
| --- | --- |
| **Scenario gym** | Four mission templates with tunable battlefield parameters and live training metrics |
| **MAPPO training** | Centralized training / decentralized execution over WebSocket |
| **ONNX deployment** | Policies run in-browser via `onnxruntime-web` for mission replay |
| **PyBullet 3D preview** | Terrain, military assets, FPV feeds, and a tactical minimap |
| **Mission hub** | Unified dashboard for training progress and 3D preview |
| **Optional stack** | Perception (YOLO), ROS2 navigation hooks, and HUD commander evaluation |

---

## Quick start

### Prerequisites

- [uv](https://docs.astral.sh/uv/) with Python 3.12
- Node.js 20+ (npm) or [Bun](https://bun.sh)
- PyBullet installed in a Python 3.12 interpreter (for 3D preview)

### 1. Install

```bash
# Backend (RL environments + API)
uv sync --project swarm --extra sim

# Frontend
cd frontend && npm install
```

### 2. Configure

```bash
cp .env.example .env
# Set PYBULLET_PYTHON to your Python 3.12 path with pybullet installed
```

Example:

```bash
PYBULLET_PYTHON=/path/to/python3.12
SIM_QUALITY=balanced
SIM_PLAYBACK_DT=0.05
```

### 3. Run

**One command (backend + frontend):**

```bash
./run-stack.sh
```

**Or two terminals:**

```bash
# Terminal 1 — API on :8787
uv run --project swarm uvicorn swarm.backend:app --host 127.0.0.1 --port 8787

# Terminal 2 — UI (usually :5173)
cd frontend && npm run dev
```

### 4. Open the app

| View | URL |
| --- | --- |
| Scenario menu | `http://localhost:5173/#/menu` |
| Training gym | `http://localhost:5173/#/gym/defend-asset` |
| 3D preview | `http://localhost:5173/#/sim/defend-asset` |
| Mission hub | `http://localhost:5173/#/outcast-virus` |

**Typical flow:** pick a scenario → train in **Gym** → open **3D preview** when status shows *Ready to run*.

---

## Architecture

```mermaid
flowchart LR
  UI[React UI] -->|REST / WS| API[FastAPI :8787]
  API --> Train[MAPPO Trainer]
  Train --> ONNX[ONNX Export]
  ONNX --> UI
  API --> Sim[PyBullet Renderer]
  Sim -->|JPEG frames| UI
  Perception[perception/] -.->|optional| Orch[outcast_virus/]
  Nav[ros2/] -.->|optional| Orch
  Orch -.->|WebSocket bus| UI
```

| Layer | Directory | Role |
| --- | --- | --- |
| UI | `frontend/` | Scenario menu, gym, 3D preview, mission hub |
| RL + API | `swarm/` | Environments, MAPPO training, sim service, HUD eval |
| Orchestrator | `outcast_virus/` | Module bus, lifecycle, integration spine |
| Perception | `perception/` | YOLO detection + tracking pipeline |
| Navigation | `ros2/` | Stereo VSLAM (ORB-SLAM3) ROS2 stack |
| 3D assets | `pybullet_swarm_video/` | Battlefield meshes and renderer |

> **Note:** Internal Python packages and route paths retain the historical `outcast_virus` / `#/outcast-virus` names for import stability. User-facing branding is **Aegis Swarm**.

---

## Scenarios

| ID | Name | Objective |
| --- | --- | --- |
| `defend-asset` | Defend Asset | Protect a fixed asset from incoming threats |
| `hunt-and-seek` | Hunt & Seek | Search an area and localize targets |
| `track-and-intercept` | Track & Intercept | Pursue and neutralize a moving target |
| `drone-vs-drone` | Drone vs Drone | Contested airspace — eliminate hostiles, hold space |

Parameter semantics: [`docs/battlefield-parameters.md`](docs/battlefield-parameters.md)

---

## Configuration

### Root `.env`

| Variable | Default | Purpose |
| --- | --- | --- |
| `PYBULLET_PYTHON` | — | Python executable with PyBullet (required for 3D preview) |
| `SIM_QUALITY` | `balanced` | Renderer quality preset |
| `SIM_PLAYBACK_DT` | `0.05` | Sim tick interval (seconds) |
| `HUD_API_KEY` | — | Optional — HUD commander evaluation |

### Frontend (optional)

| Variable | Purpose |
| --- | --- |
| `VITE_TRAIN_API_URL` | Backend REST base (default: Vite proxy → `:8787`) |
| `VITE_TRAIN_WS_URL` | Training WebSocket |
| `VITE_TRAIN_TIMESTEPS` | Default training steps (default: `120000`) |
| `VITE_AUTO_TRAIN_SERVICE=1` | Auto-start backend when running `npm run dev` |

---

## Development

```bash
# Frontend lint + production build
cd frontend && npm run lint && npm run build

# Perception node (standalone, optional)
cd perception && pip install -r requirements.txt && python main.py

# HUD commander evaluation (requires HUD_API_KEY)
./hud-eval.sh
```

### Module docs

- [`frontend/README.md`](frontend/README.md) — UI routes and structure
- [`perception/README.md`](perception/README.md) — Targeting pipeline
- [`swarm/SWARM_COMMAND_README.md`](swarm/SWARM_COMMAND_README.md) — HUD command environment
- [`pybullet_swarm_video/README.md`](pybullet_swarm_video/README.md) — 3D renderer
- [`docs/api_contract_notes.md`](docs/api_contract_notes.md) — HUD / Modal API notes

---

## Troubleshooting

**Port 8787 already in use**

```bash
lsof -ti :8787 | xargs kill
```

**3D preview shows a blank canvas**

Set `PYBULLET_PYTHON` in `.env` to a Python 3.12 interpreter with `pybullet` installed, then restart the backend.

**Sim frozen after switching scenarios**

Only one PyBullet instance runs at a time. Switch tabs or scenarios cleanly — the UI stops the previous sim before starting a new one.

**Frontend build errors about missing modules**

Ensure config files exist (`vite.config.ts`, `tsconfig*.json`) and run `npm install` from `frontend/`.

---

## Project structure

```
aegis-swarm/
├── frontend/              React UI (Vite + TypeScript)
├── swarm/                 RL environments, MAPPO, FastAPI backend
├── pybullet_swarm_video/  3D battlefield renderer
├── outcast_virus/         Orchestrator bus (internal module name)
├── perception/            YOLO perception pipeline (optional)
├── ros2/                  VSLAM ROS2 integration (optional)
├── docs/                  Parameter and API reference
├── run-stack.sh           Start backend + frontend
└── hud-eval.sh            HUD evaluation wrapper
```

---

## License

MIT — see [`LICENSE`](LICENSE). Third-party 3D assets are cached under `pybullet_swarm_video/resources/`; see `ASSETS_NEEDED.md` for attribution.
