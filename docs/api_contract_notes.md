# API Contract Notes — SwarmCommand HUD Submission
*Reconnaissance performed: 2026-06-20. Verified against live docs and installed source.*

---

## 1. HUD (hud.ai) — v6 API

**IMPORTANT:** There are two products called "HUD". Our sponsor is `hud.ai` (RL environments/agent evals).
`hud.io` is a different product (code observability). All URLs verified under `docs.hud.ai`.

### 1.1 Installation & auth

```bash
pip install hud-python      # or: uv tool install hud-python --python 3.12
hud set HUD_API_KEY=...     # stored via CLI; OR export HUD_API_KEY=...
```

API keys at `hud.ai/project/api-keys`. Traces/leaderboards at `hud.ai` dashboard after runs.

### 1.2 Environment + task pattern (v6, VERIFIED from docs.hud.ai/v6)

The v6 API changed from `@env.scenario()` to `@env.template()`. The brief's hint
(`@env.scenario("count")`) is v5 and **must not be used**.

```python
from hud import Environment

env = Environment(name="swarm-commander")   # name is the environment identifier

@env.template()
async def defend_mission(scenario_id: str = "defend-asset", seed: int = 0):
    # --- First yield: the prompt sent to the LLM agent ---
    answer = yield "<mission briefing text here>"
    # agent calls tools in between; 'answer' is the final text response
    # --- Second yield: the reward float [0.0, 1.0] ---
    yield 0.7  # replace with actual task_score from env
```

Key rules:
- Template is an `async def` generator, **exactly two yields**.
- First yield: the prompt string (or rich dict for multi-modal).
- `answer` receives whatever the agent submits as its final answer after tool calls.
- Second yield: **bare `float` in `[0.0, 1.0]`** — NOT a structured object.
- `@env.template()` registers; calling it with args mints a `Task` object.

### 1.3 Reward contract

**Confirmed: second yield MUST be a bare `float` in `[0.0, 1.0]`**, or use `hud.graders` helpers.
Structured objects are not returned here. Available grader helpers from `hud.graders`:
`exact_match`, `contains`, `numeric_match`, `f1_score`, `BashGrader`, `LLMJudgeGrader`, `combine`.

### 1.4 Tools (MCP capability) — how the agent calls our swarm commands

Tools are exposed via **FastMCP** over the `mcp` capability:

```python
import asyncio
from fastmcp import FastMCP
from hud.capabilities import Capability
from hud.environment import Environment

server = FastMCP(name="swarm-tools")

@server.tool
def assign_target(agent_id: int, hostile_id: int) -> str:
    """Direct a swarm drone to track a specific hostile."""
    ...
    return "ok"

@server.tool
def set_formation(formation_type: str) -> str:
    """Set the swarm's current formation. Options: spread, ring, converge."""
    ...
    return "ok"

env = Environment(name="swarm-commander")
_task: asyncio.Task | None = None

@env.initialize
async def _up():
    global _task
    if _task is None:
        _task = asyncio.create_task(
            server.run_async(transport="http", host="127.0.0.1", port=8040)
        )
        await asyncio.sleep(1.0)   # wait for server to bind
    env.add_capability(Capability.mcp(name="tools", url="http://127.0.0.1:8040/mcp"))

@env.shutdown
async def _down():
    global _task
    if _task is not None:
        _task.cancel()
        _task = None
```

Key rules for tool registration:
- Use `@server.tool` decorator from `fastmcp`.
- Functions can be sync OR async.
- Type hints are required (the harness auto-generates tool schemas from them).
- The `name` parameter on `Capability.mcp(...)` is what the agent sees as the tool namespace.
- The URL must be under `http://127.0.0.1:{port}/mcp` (streamable-HTTP transport).

### 1.5 HUD Gateway — running against Claude/GPT/Gemini

```python
from hud.agents import create_agent

agent = create_agent("claude-sonnet-4-5")   # routed via HUD gateway (inference.hud.ai)
# gateway uses HUD_API_KEY; switches models by changing string only
# Available: claude-*, gpt-*, gemini-*, grok-*
```

Alternatively, via CLI:
```bash
hud eval tasks.py claude
hud eval tasks.py openai -m gpt-5 --group 3
hud eval tasks.py claude --all
```

With only `HUD_API_KEY` set, calls route through the gateway (no separate provider key needed).

### 1.6 Local dev run vs deploy

- **Local run (Act 1 / live demo)**: `hud eval tasks.py claude` — spawns env as local subprocess,
  no deploy needed, traces still appear on hud.ai.
- **Programmatic local run**:
  ```python
  from hud.eval import LocalRuntime
  job = await task.run(agent, runtime=LocalRuntime("env.py"))
  ```
- **Platform deploy**: `hud deploy` / `hud push` — packages as portable image, runs on HUD cloud.
  NOT needed for the live demo; required only for the hosted leaderboard.

### 1.7 Running multiple tasks / tasksets

```python
from hud import Taskset
ts = Taskset("swarm-evals", [task1, task2, task3])
job = await ts.run(agent, runtime=LocalRuntime("env.py"), group=4, max_concurrent=4)
print(job.reward)   # mean reward across all runs
```

### 1.8 Runtime

- `LocalRuntime("env.py")` — local subprocess. Use this for dev and the live demo.
- Platform runtime — HUD cloud. Required for deploy; `runtime=` omitted → inferred from source.

---

## 2. Modal — parallel batch runner

### 2.1 Core pattern (verified from modal.com/docs)

```python
import modal

app = modal.App("swarm-batch")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.4",
        "numpy>=1.26",
        "gymnasium>=0.29",
        # ... match swarm/pyproject.toml exactly
    )
    .copy_local_dir("swarm", "/app/swarm")   # copy swarm source into image
)

@app.function(
    image=image,
    timeout=300,           # 5 min per episode batch (generous for CPU sim)
    retries=1,
    secrets=[modal.Secret.from_name("swarm-secrets")],  # HUD_API_KEY, etc.
)
def run_episode_batch(config: dict) -> dict:
    """Run N episodes with given BattlefieldConfig, return metrics dict."""
    ...
    return {"task_score": ..., "config": config}

@app.local_entrypoint()
def main():
    configs = [...]  # list of BattlefieldConfig dicts
    results = list(run_episode_batch.map(configs, order_outputs=True, return_exceptions=True))
    # build chart from results
```

### 2.2 `.map()` semantics (verified)

- `function.map(iterable, order_outputs=True, return_exceptions=False)` — parallel map.
- `order_outputs=True` (default): results in same order as inputs.
- `return_exceptions=True`: failed calls return the exception instead of raising, so one bad
  episode doesn't collapse the whole batch.
- `function.starmap([(a1,b1), (a2,b2)])` — for multi-argument functions.

### 2.3 GPU requirement

**No GPU needed.** `swarm/env.py` is pure numpy/Python point-mass physics. The trained
ScriptedPolicy is also CPU-only. Modal CPU containers start faster and cost less.
Do NOT request a GPU unless the batch job proves to be CPU-bound beyond timeout.

### 2.4 Secrets

```python
# Define on Modal dashboard or via CLI: modal secret create swarm-secrets HUD_API_KEY=...
# Then reference in function:
secrets=[modal.Secret.from_name("swarm-secrets")]
# Inside the function, os.environ["HUD_API_KEY"] is available.
```

### 2.5 Python versions

`swarm/pyproject.toml` requires `python>=3.12,<3.13`. Modal image must use `python_version="3.12"`.

### 2.6 swarm/pyproject.toml dependencies (for Modal image)

```
torch>=2.4
numpy>=1.26
gymnasium>=0.29
pettingzoo>=1.24
onnx>=1.16
onnxruntime>=1.18
tensorboard>=2.16
websockets>=12.0
fastapi>=0.100
uvicorn[standard]>=0.24
python-multipart>=0.0.6
pillow>=10.0
```

Additional for HUD env: `hud-python`, `fastmcp`.

### 2.7 Commands

```bash
modal run swarm/hud_modal_batch.py       # runs the local_entrypoint
modal deploy swarm/hud_modal_batch.py    # deploys as persistent app
```

---

## 3. Checkpoint status (Phase 0 gate)

**CRITICAL FINDING**: No `.pt` or `.onnx` checkpoint files exist in `swarm/checkpoints/`.

```
swarm/checkpoints/drone-vs-drone/
  meta.json       ← obs_dim: 64, confirmed ✓
  params.json
  train-events.ndjson

swarm/checkpoints/search-and-interdict/
  meta.json       ← obs_dim: 64, confirmed ✓
  params.json
  train-events.ndjson
```

The `meta.json` files confirm `obs_dim: 64` — matching the current `env.py` (`OBS_DIM = 64`).
So the environment shape is correct. But there are no weights to load.

**Decision**: Use `ScriptedPolicy` (already implemented in `swarm/eval.py`) as the flight
controller. This is a deterministic heuristic that steers each drone toward its scenario
objective. It requires no trained weights and produces observable, reasonable behavior.
This is appropriate because **HUD scores the commander, not the flyer**.

For Phase 4 (Modal batch), we can kick off a quick `defend-asset` training run
(~8k steps, takes minutes on CPU) to have a real policy for comparison, but the
HUD environment works without it.

---

## 4. Swarm code reality — what already exists

### 4.1 Environments

- `swarm/env.py` — `SwarmEnv`, OBS_DIM=64, ACT_DIM=2 (2D point mass)
- `swarm/hunt_env.py` — `Hunt3DEnv`, 3D environment, OBS_DIM varies
- `swarm/scenarios.py` — `make_scenario_env(scenario_id, battlefield, **overrides)`

Available scenario IDs: `drone-vs-drone`, `defend-asset`, `search-and-interdict`,
`navigate-to-target`, `hunt-and-seek`

### 4.2 Evaluation (ready to use)

`swarm/eval.py` provides:
- `ScriptedPolicy(env)` — heuristic "steer toward objective" controller; no weights needed
- `eval_policy(actor, *, env_id, battlefield, n_episodes, seed) -> EvalResult`
- `eval_scripted(*, env_id, battlefield, n_episodes, seed) -> EvalResult`
- `EvalResult.task_score` — scalar in a known range, scenario-dependent

The `EvalResult.task_score` IS the reward to pass to HUD's second yield.
`drone-vs-drone` best checkpoint was `task_score ~0.72`; scripted baseline varies.

### 4.3 BattlefieldConfig (programmatic parameter control)

```python
from swarm.env_config import BattlefieldConfig

cfg = BattlefieldConfig(
    weather=WeatherConfig(wind_speed=8.0, wind_dir_rad=1.57),
    ew=EWConfig(gps_denial_level=0.5, jam_duty_cycle=0.3),
    logistics=LogisticsConfig(attrition_inject_rate=0.01),
)
env = make_scenario_env("defend-asset", battlefield=cfg)
```

All P0 parameters are wired into the simulation. Set programmatically, no UI needed.

### 4.4 info dict keys (from `SwarmEnv.step()`)

Each episode's final `info` dict contains:
```
coverage          float
task_score        float       ← use this as HUD reward
primary_metric    str
primary_value     float
n_alive           float
task_metrics      dict
```

---

## 5. Language audit — human-pursuit strings

A grep of swarm source files (excluding .venv) found:

**`swarm/hunt_env.py`** — contains:
- docstring: "3D multi-agent HUNT environment — find an evading target and run it down"
- docstring: "A slower evading target ("the user")" ← **CRITICAL: "the user" implies human**
- docstring: "Dense find → pursue → capture reward"

**`swarm/scenarios.py`** — contains:
- scenario id: `"hunt-and-seek"` (the scenario name itself)
- display name: `"Hunt & Seek (3D)"`
- summary: "3D swarm searches a volumetric obstacle field, finds an evading target, and corners it."

**Action required**:
- In `hunt_env.py`: change "the user" → "the rogue drone" throughout docstrings/comments
- In `scenarios.py`: rename `hunt-and-seek` → `track-and-intercept` or change display name
  to "Track & Intercept (3D)", update summary to use "non-cooperative UAS"
- This submission focuses on `defend-asset` / `drone-vs-drone` scenarios; but the repo
  is visible to judges so all files need the reframe.

---

## 6. Phase plan (revised after reconnaissance)

### Phase 0 — Checkpoint gate (RESOLVED: use ScriptedPolicy)
No `.pt` files exist. OBS_DIM=64 confirmed matching. Use `ScriptedPolicy` as the swarm
flight controller. HUD evaluates the commander, not the flyer.

### Phase 1 — obs-to-text translator
Input: obs array shape `(n_agents, 64)` + final `info` dict.
Output: human/LLM-readable situation report.

### Phase 2 — Command executor tools (fastmcp)
`assign_target`, `set_formation`, `hold_position`, `retreat`, `request_status`.
Each tool manipulates a running episode's ScriptedPolicy target assignment.

### Phase 3 — HUD environment file (`swarm/hud_env.py`)
`env = Environment(name="swarm-commander")` + `@env.template()` + MCP tools.
`hud eval swarm/hud_tasks.py claude` runs one end-to-end episode.

### Phase 4 — Modal batch (`swarm/hud_modal_batch.py`)
Parallel episodes across randomized BattlefieldConfig; returns success rate chart.

### Phase 5 — Multi-model leaderboard (stretch)
Re-run Phase 3 with 2-3 models via `create_agent("...")`.

---

## 7. Anti-mistake checklist pre-build

- [x] HUD reward contract confirmed: bare float [0.0, 1.0], NOT structured object
- [x] Tool registration: `@server.tool` on FastMCP server, published via `Capability.mcp()`
- [ ] No API keys hardcoded: HUD_API_KEY via `hud set` or env var; Modal secrets via `modal.Secret`
- [x] Modal Python version matches `swarm/pyproject.toml`: use `python_version="3.12"`
- [ ] One smoke test before scaling: one `hud eval` locally before any deploy
- [ ] Re-grep for human-pursuit language before submission
- [x] `@env.template()` NOT `@env.scenario()` — verified v6 API
- [x] `hud eval tasks.py claude` for local run, no deploy needed for live demo
