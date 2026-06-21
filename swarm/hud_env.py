"""hud_env.py — SwarmCommand HUD environment.

HUD × YC Hackathon 2026. Wraps the Outcast Virus swarm sim as a HUD v6 environment.

The flight policy is already decided (ScriptedPolicy — deterministic heuristic).
This environment evaluates the LLM *commander*: it reads a situation report,
calls tools to issue tactical orders, and HUD grades the resulting episode outcome.

Usage (local dev):
    export HUD_API_KEY=...
    PYTHONPATH=. uv run --project swarm hud eval swarm/hud_env.py claude

Usage (programmatic):
    from hud.agents import create_agent
    from hud.eval import LocalRuntime
    import asyncio

    async def run():
        from swarm.hud_tasks import TASKS
        agent = create_agent("claude-sonnet-4-5")
        job = await TASKS.run(agent, runtime=LocalRuntime("swarm/hud_env.py"))
        print(job.reward)

    asyncio.run(run())
"""

from __future__ import annotations

import asyncio
import os
import sys
from typing import Any

# Ensure swarm package is importable when this file is loaded as the env entry-point
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from fastmcp import FastMCP
from hud.capabilities import Capability
from hud.environment import Environment

from swarm.commander.command_executor import CommandState, apply_commands
from swarm.commander.obs_translator import obs_to_sitrep
from swarm.env_config import BattlefieldConfig, EWConfig, LogisticsConfig, WeatherConfig
from swarm.eval import ScriptedPolicy
from swarm.scenarios import make_scenario_env


# ── shared MCP server + command state ─────────────────────────────────────────
_mcp = FastMCP(name="swarm-tools")
_state = CommandState()
_server_task: asyncio.Task | None = None


def _free_port() -> int:
    """Ask the OS for an available TCP port."""
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


_SERVER_PORT = _free_port()


@_mcp.tool
def assign_target(agent_id: int, hostile_id: int) -> str:
    """Direct a specific friendly drone to intercept a hostile UAS.

    Args:
        agent_id: Index of the friendly drone (0 to n_agents-1).
        hostile_id: Index of the hostile to intercept (0-based, see sitrep).
    """
    return _state.assign_target(agent_id, hostile_id)


@_mcp.tool
def set_formation(formation_type: str) -> str:
    """Set the overall swarm formation.

    Args:
        formation_type: One of 'spread' (maximize coverage),
                        'ring' (orbit around asset center),
                        'converge' (collapse toward centroid),
                        'default' (let scripted policy decide).
    """
    return _state.set_formation(formation_type)


@_mcp.tool
def hold_position(agent_id: int) -> str:
    """Freeze a drone at its current position.

    Args:
        agent_id: Index of the drone to freeze.
    """
    return _state.hold_position(agent_id)


@_mcp.tool
def retreat(agent_id: int) -> str:
    """Order a drone to fall back toward the asset / center of the operational area.

    Args:
        agent_id: Index of the drone to retreat.
    """
    return _state.retreat(agent_id)


@_mcp.tool
def request_status() -> str:
    """Return the current commander state: formation, assignments, held/retreating drones."""
    return _state.request_status()


# ── HUD Environment ────────────────────────────────────────────────────────────
env = Environment(name="swarm-commander")


@env.initialize
async def _start_mcp():
    global _server_task
    if _server_task is None or _server_task.done():
        _server_task = asyncio.create_task(
            _mcp.run_async(transport="http", host="127.0.0.1", port=_SERVER_PORT)
        )
        await asyncio.sleep(1.0)   # let the server bind
    env.add_capability(
        Capability.mcp(name="swarm-tools", url=f"http://127.0.0.1:{_SERVER_PORT}/mcp")
    )


@env.shutdown
async def _stop_mcp():
    global _server_task
    if _server_task is not None:
        _server_task.cancel()
        try:
            await _server_task
        except asyncio.CancelledError:
            pass
        _server_task = None


# ── Task template ──────────────────────────────────────────────────────────────

@env.template()
async def command_swarm(
    scenario_id: str = "defend-asset",
    seed: int = 0,
    battlefield_kwargs: dict[str, Any] | None = None,
):
    """One full episode: the LLM commander reads a sitrep and issues tactical orders.

    The episode runs the scenario with the ScriptedPolicy as the flight controller.
    The commander's tool calls modify target assignments and formation before execution.
    HUD grades the episode on the scenario's primary task metric (e.g. asset integrity).

    Reward mapping (normalized to [0, 1]):
      - task_score from SwarmEnv.step() info dict, already in [0, 1].
    """
    _state.reset()

    # Build BattlefieldConfig from kwargs if provided
    battlefield = _build_battlefield(scenario_id, battlefield_kwargs or {})

    # Stand up the environment
    sim_env = make_scenario_env(scenario_id, battlefield=battlefield, seed=seed)
    scripted = ScriptedPolicy(sim_env)

    obs = sim_env.reset(seed=seed)
    t = 0
    max_steps = sim_env.max_steps
    info: dict[str, Any] = {"task_score": 0.0, "coverage": 0.0}
    final_obs = obs.copy()

    # ── First yield: situation report prompt ────────────────────────────────
    sitrep = obs_to_sitrep(obs, info, scenario_id, t=0, max_steps=max_steps)
    mission_briefing = _mission_briefing(scenario_id, battlefield) + "\n\n" + sitrep
    answer = yield mission_briefing

    # ── Execute episode with commander overrides ──────────────────────────
    # Run the full episode; commander decisions already registered via tool calls.
    done = False
    while not done:
        with torch.no_grad():
            base_actions = scripted(torch.from_numpy(obs)).numpy().astype(np.float32)
        actions = apply_commands(obs, base_actions, _state, sim_env)
        obs, _reward, dones, info = sim_env.step(actions)
        final_obs = obs.copy()
        done = bool(dones.any())
        t += 1

    # ── Second yield: reward ───────────────────────────────────────────────
    task_score = float(info.get("task_score", info.get("coverage", 0.0)))
    task_score = max(0.0, min(1.0, task_score))
    yield task_score


def _build_battlefield(scenario_id: str, kwargs: dict[str, Any]) -> BattlefieldConfig | None:
    """Construct a BattlefieldConfig from flat keyword overrides."""
    if not kwargs:
        return None
    # Accept flat keys: wind_speed, wind_dir_rad, gps_denial_level, jam_duty_cycle,
    # attrition_inject_rate, battery_envelope_sec
    weather = WeatherConfig(
        wind_speed=float(kwargs.get("wind_speed", 0.0)),
        wind_dir_rad=float(kwargs.get("wind_dir_rad", 0.0)),
    )
    ew = EWConfig(
        gps_denial_level=float(kwargs.get("gps_denial_level", 0.0)),
        jam_duty_cycle=float(kwargs.get("jam_duty_cycle", 0.0)),
    )
    logistics = LogisticsConfig(
        attrition_inject_rate=float(kwargs.get("attrition_inject_rate", 0.0)),
        battery_envelope_sec=float(kwargs.get("battery_envelope_sec", 300.0)),
    )
    return BattlefieldConfig(
        weather=weather,
        ew=ew,
        logistics=logistics,
    )


def _mission_briefing(scenario_id: str, battlefield: BattlefieldConfig | None) -> str:
    """Generate a concise mission briefing for the LLM commander."""
    scenario_descriptions = {
        "defend-asset": (
            "MISSION: DEFEND ASSET\n"
            "A friendly command node is positioned at the center of the operational area. "
            "Multiple hostile UAS are inbound. Your task is to command the swarm to intercept "
            "them before they breach the defended perimeter. "
            "Minimize breaches; maximize intercepts."
        ),
        "drone-vs-drone": (
            "MISSION: AERIAL INTERDICTION\n"
            "Hostile UAS are contesting the operational airspace. "
            "Command your swarm to engage and neutralize them. "
            "After neutralization, establish a defensive orbit to deny the area."
        ),
        "search-and-interdict": (
            "MISSION: SEARCH AND INTERDICT\n"
            "A non-cooperative UAS has entered the operational area. Its position is unknown. "
            "Command your swarm to search efficiently, establish contact, then converge and interdict."
        ),
        "navigate-to-target": (
            "MISSION: NAVIGATE TO TARGET\n"
            "A single drone must navigate through a cluttered obstacle field to reach the objective. "
            "Provide guidance to avoid obstacles and reach the goal zone."
        ),
    }

    briefing = scenario_descriptions.get(
        scenario_id,
        f"MISSION: {scenario_id.upper().replace('-', ' ')}\nCommand the swarm to complete the assigned objective."
    )

    if battlefield is not None:
        conditions = []
        ws = battlefield.weather.wind_speed
        if ws > 2.0:
            conditions.append(f"Wind: {ws:.0f} units/s")
        gps = battlefield.ew.gps_denial_level
        if gps > 0.1:
            conditions.append(f"GPS degraded: {gps:.0%}")
        jam = battlefield.ew.jam_duty_cycle
        if jam > 0.1:
            conditions.append(f"EW jamming: {jam:.0%} duty cycle")
        attrition = battlefield.logistics.attrition_inject_rate
        if attrition > 0.005:
            conditions.append(f"Drone attrition risk: {attrition:.1%}/step")
        if conditions:
            briefing += "\n\nBATTLEFIELD CONDITIONS: " + " | ".join(conditions)

    return briefing


# ---------------------------------------------------------------------------
# Taskset — co-located with the Environment so HUD can find both in one file.
# Run: PYTHONPATH=. uv run --project swarm hud eval swarm/hud_env.py claude
# ---------------------------------------------------------------------------

from hud import Taskset as _Taskset


def _make_task(slug: str, **kwargs):
    """Mint a task with an explicit slug to avoid HUD duplicate-slug errors."""
    t = command_swarm(**kwargs)
    return t.model_copy(update={"slug": slug})


TASKS = _Taskset("swarm-commander", [
    _make_task("defend-clean",      scenario_id="defend-asset",   seed=42, battlefield_kwargs={}),
    _make_task("defend-wind-jam",   scenario_id="defend-asset",   seed=7,  battlefield_kwargs={"wind_speed": 6.0, "wind_dir_rad": 0.785, "jam_duty_cycle": 0.25}),
    _make_task("drone-vs-drone-clean", scenario_id="drone-vs-drone", seed=0, battlefield_kwargs={}),
    _make_task("defend-gps-denied", scenario_id="defend-asset",   seed=99, battlefield_kwargs={"gps_denial_level": 0.6, "attrition_inject_rate": 0.008}),
])
