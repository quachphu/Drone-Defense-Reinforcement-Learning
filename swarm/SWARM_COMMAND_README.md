# SwarmCommand — HUD Commander Evaluation

> Aegis Swarm teaches drones to fly. SwarmCommand teaches an LLM to command them.
> HUD scores the commanding, not the flying.

## What this is

A HUD environment that wraps the Aegis Swarm simulator (5-drone point-mass, MAPPO-trained).
An LLM plays the commander role: it reads a situation report, calls tools to issue tactical orders
(`assign_target`, `set_formation`, `hold_position`, `retreat`), and HUD grades the resulting
episode outcome (asset integrity, kill rate, etc.).

## Quick start

```bash
# 1. Install dependencies
uv sync --project swarm

# 2. Set your API key (get one at hud.ai/project/api-keys)
export HUD_API_KEY=your-key-here

# 3. Run one episode with Claude as commander
hud eval swarm/hud_tasks.py claude

# 4. Run all four tasks
hud eval swarm/hud_tasks.py claude --all

# 5. Run the parallel battlefield sweep (scripted baseline)
uv run --project swarm python swarm/hud_modal_batch.py --local

# 6. Run on Modal (parallel containers, set up modal first: modal setup)
modal run swarm/hud_modal_batch.py

# 7. Multi-model leaderboard (stretch, requires HUD_API_KEY)
uv run --project swarm python swarm/hud_leaderboard.py
```

## File map

```
swarm/
  hud_env.py               HUD Environment + @env.template (Phase 3)
  hud_tasks.py             Taskset: 4 scenarios (defend-asset, drone-vs-drone, ...)
  hud_modal_batch.py       Modal parallel batch runner (Phase 4)
  hud_leaderboard.py       Multi-model leaderboard (Phase 5, stretch)
  commander/
    obs_translator.py      obs (n,64) + info → situation report string (Phase 1)
    command_executor.py    CommandState + apply_commands() (Phase 2)
  batch_results.json       Last scripted baseline run (auto-generated)
```

## Architecture

```
LLM Commander (Claude / GPT / Gemini via HUD Gateway)
    │  calls tools via MCP
    ▼
FastMCP server (hud_env.py):
  assign_target(agent_id, hostile_id)
  set_formation(formation_type)
  hold_position(agent_id)
  retreat(agent_id)
  request_status()
    │  writes to CommandState
    ▼
SwarmRunner (inside @env.template generator):
  make_scenario_env("defend-asset")
  ScriptedPolicy  ←  applies CommandState overrides via apply_commands()
  episode loop → info dict → task_score → HUD reward
```

## Scenarios

| ID | Name | Primary metric | Scripted baseline |
|---|---|---|---|
| `defend-asset` | Defend Asset | asset_integrity | ~0.75 |
| `drone-vs-drone` | Aerial Interdiction | task_score (kill+orbit) | ~0.72 |
| `search-and-interdict` | Search & Interdict | task_score | ~0.68 |
| `navigate-to-target` | Navigate to Target | task_score | ~0.80 |

## Battlefield parameters (Phase 4 sweep)

All P0 parameters wired into `SwarmEnv`:

| Parameter | Range | Effect |
|---|---|---|
| `wind_speed` | 0–15 | Drift added to position each step |
| `wind_dir_rad` | 0–2π | Wind direction |
| `gps_denial_level` | 0–1 | Gaussian noise on own-position obs |
| `jam_duty_cycle` | 0–1 | Neighbor slot dropout probability |
| `attrition_inject_rate` | 0–0.05 | Per-step random agent kill probability |
| `battery_envelope_sec` | 30–600 | Episode length |

## Checklist

- [x] HUD reward contract: bare float [0.0, 1.0] — confirmed from installed source
- [x] Tools via `@fastmcp.tool` on FastMCP server, published via `Capability.mcp()`
- [x] No API keys hardcoded — HUD_API_KEY via env var, Modal secrets via `modal.Secret`
- [x] Modal Python 3.12 matches `swarm/pyproject.toml`
- [x] Smoke tests: task minting, generator drive, reward type, local batch
- [x] Human-pursuit language removed — `hunt-and-seek` → `track-and-intercept`; "the user" → "the rogue drone"
- [x] `@env.template()` (v6) not `@env.scenario()` (v5)
- [x] `hud eval tasks.py claude` for local run, no deploy needed
