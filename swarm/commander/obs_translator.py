"""obs_translator.py — translate a SwarmEnv observation + info dict into a human/LLM-readable
situation report for the swarm commander.

Observation layout (OBS_DIM=64, per agent, float32):
  [0:2]   own position (x, y), normalized to ~[-1, 1] over world_half
  [2:4]   own velocity (vx, vy), last applied action [-1, 1]
  [4:10]  K=3 nearest-neighbor relative positions (dx, dy) each, zero-filled if dead/jammed
  [10:35] PATCH=5 local coverage patch (5x5), flattened row-major; 1.0=covered/OOB, 0.0=uncovered
  [35:47] M=3 nearest obstacles: (dx/h, dy/h, sx/h, sy/h) per slot, zero=empty
  [47:63] task features (16 floats, layout varies by scenario_id)
  [63]    role flag, normalized [0, 1]
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

# Obs layout constants (must match swarm/env.py defaults)
_OWN_START = 0
_OWN_END = 4
_NEIGHBOR_START = 4
_NEIGHBOR_END = 10
_K = 3
_PATCH_START = 10
_PATCH_END = 35   # 5*5 = 25
_OBSTACLE_START = 35
_OBSTACLE_END = 47   # 3*4 = 12
_TASK_START = 47
_TASK_END = 63
_ROLE_IDX = 63

_WORLD_HALF = 10.0
_MAX_SPEED = 6.0   # world-units/s at full throttle


def _bearing_str(dx: float, dy: float) -> str:
    """Convert a (dx, dy) offset to an approximate compass/clock bearing."""
    angle_deg = math.degrees(math.atan2(dy, dx))
    # Convert to clock-face bearing (0° = East)
    dirs = ["E", "NE", "N", "NW", "W", "SW", "S", "SE"]
    idx = round((angle_deg % 360) / 45) % 8
    return dirs[idx]


def _dist_world(dx_norm: float, dy_norm: float) -> float:
    """Convert normalized offset back to approximate world units."""
    return math.sqrt((dx_norm * _WORLD_HALF) ** 2 + (dy_norm * _WORLD_HALF) ** 2)


def obs_to_sitrep(
    obs: np.ndarray,
    info: dict[str, Any],
    scenario_id: str,
    t: int = 0,
    max_steps: int = 280,
) -> str:
    """Produce a plain-English situation report from the swarm observation.

    Args:
        obs: Shape (n_agents, 64) float32 array from SwarmEnv.
        info: Final step info dict from SwarmEnv (contains task_score, coverage, etc.).
        scenario_id: One of 'defend-asset', 'drone-vs-drone', 'search-and-interdict', etc.
        t: Current timestep.
        max_steps: Episode length for time-remaining calculation.

    Returns:
        A multi-line string situation report.
    """
    n = obs.shape[0]
    lines: list[str] = []

    # ── header ──────────────────────────────────────────────────────────────────
    steps_remaining = max_steps - t
    time_remaining_s = steps_remaining * 0.1   # DT = 0.1s
    lines.append(f"=== SWARM SITUATION REPORT ===")
    lines.append(f"Scenario: {scenario_id.upper().replace('-', ' ')}")
    lines.append(f"Time remaining: {time_remaining_s:.0f}s ({steps_remaining} steps)")
    lines.append("")

    # ── asset / task status from info ────────────────────────────────────────
    task_score = info.get("task_score", info.get("coverage", 0.0))
    primary_metric = info.get("primary_metric", "task_score")
    primary_value = info.get("primary_value", task_score)
    n_alive = int(info.get("n_alive", n))
    coverage = info.get("coverage", 0.0)

    lines.append(f"MISSION STATUS")
    lines.append(f"  Drones operational: {n_alive}/{n}")
    lines.append(f"  {primary_metric}: {primary_value:.2f}")
    lines.append(f"  Coverage: {coverage:.0%}")

    task_metrics = info.get("task_metrics", {})
    if scenario_id == "defend-asset":
        breaches = int(task_metrics.get("breaches", info.get("breaches", 0)))
        intercepts = int(task_metrics.get("intercepts", info.get("intercepts", 0)))
        asset_integrity = task_metrics.get("asset_integrity", info.get("asset_integrity", 1.0))
        lines.append(f"  Asset integrity: {asset_integrity:.0%}")
        lines.append(f"  Intercepts made: {intercepts}  |  Breaches: {breaches}")
    elif scenario_id == "drone-vs-drone":
        hostiles_alive = int(task_metrics.get("hostiles_alive", info.get("n_hostile_alive", 0)))
        hostiles_elim = int(task_metrics.get("hostiles_eliminated", info.get("hostiles_eliminated", 0)))
        kill_rate = task_metrics.get("kill_rate", 0.0)
        lines.append(f"  Hostile UAS remaining: {hostiles_alive}")
        lines.append(f"  Hostiles neutralized: {hostiles_elim}  (kill rate {kill_rate:.0%})")
    elif scenario_id == "search-and-interdict":
        contact_made = bool(task_metrics.get("contact_made", 0))
        intercept_success = bool(task_metrics.get("intercept_success", 0))
        lines.append(f"  Target contact: {'ESTABLISHED' if contact_made else 'NOT YET'}")
        lines.append(f"  Intercept: {'SUCCESS' if intercept_success else 'PENDING'}")
    elif scenario_id == "moving-target-track":
        custody = task_metrics.get("custody_fraction", 0.0)
        lines.append(f"  Target custody: {custody:.0%}")
    lines.append("")

    # ── per-agent status ──────────────────────────────────────────────────────
    lines.append("DRONE STATUS")
    for i in range(n):
        o = obs[i]
        px, py = float(o[0]) * _WORLD_HALF, float(o[1]) * _WORLD_HALF
        vx, vy = float(o[2]) * _MAX_SPEED, float(o[3]) * _MAX_SPEED
        speed = math.sqrt(vx**2 + vy**2)

        # Jammed neighbor slots (how many are zeroed out)
        neighbor_slots = o[_NEIGHBOR_START:_NEIGHBOR_END].reshape(_K, 2)
        jammed_slots = int(np.all(neighbor_slots == 0.0, axis=1).sum())
        comms_health = f"comms {_K - jammed_slots}/{_K} slots OK" if jammed_slots else "comms clear"

        # Nearest obstacle
        obs_block = o[_OBSTACLE_START:_OBSTACLE_END].reshape(3, 4)
        nearest_obs_dist = _WORLD_HALF * 2  # default: no obstacle
        for slot in obs_block:
            if slot[0] != 0.0 or slot[1] != 0.0:
                d = _dist_world(float(slot[0]), float(slot[1]))
                nearest_obs_dist = min(nearest_obs_dist, d)
        obs_str = f"nearest obstacle {nearest_obs_dist:.1f}m" if nearest_obs_dist < _WORLD_HALF else "no obstacles nearby"

        # Task cues (first two task features are typically bearing to objective)
        task_block = o[_TASK_START:_TASK_END]
        obj_dx, obj_dy = float(task_block[0]), float(task_block[1])
        obj_dist = _dist_world(obj_dx, obj_dy)
        bearing = _bearing_str(obj_dx, obj_dy)

        lines.append(
            f"  Drone {i}: pos=({px:+.1f},{py:+.1f})m  spd={speed:.1f}m/s  "
            f"obj={bearing} {obj_dist:.1f}m  {comms_health}  {obs_str}"
        )
    lines.append("")

    # ── patch coverage (approximate frontier summary) ────────────────────────
    # Aggregate across agents: how much of the local neighborhood is uncovered
    patch_blocks = obs[:, _PATCH_START:_PATCH_END]
    uncovered_frac = float(1.0 - patch_blocks.mean())
    if uncovered_frac > 0.5:
        lines.append(f"AREA COVERAGE: {(1 - uncovered_frac):.0%} of local patches covered — significant unexplored area nearby.")
    else:
        lines.append(f"AREA COVERAGE: {(1 - uncovered_frac):.0%} of local patches covered — area well covered.")
    lines.append("")

    # ── recommended actions ───────────────────────────────────────────────────
    lines.append("AVAILABLE COMMANDS")
    lines.append("  assign_target(agent_id, hostile_id)  — direct one drone to intercept a specific hostile")
    lines.append("  set_formation(formation_type)         — set swarm formation: 'spread', 'ring', 'converge'")
    lines.append("  hold_position(agent_id)               — freeze a drone at current position")
    lines.append("  retreat(agent_id)                     — move drone back toward asset/base")
    lines.append("  request_status()                      — re-fetch this status report")
    lines.append("")
    lines.append("Issue your command or series of commands. When done, reply DONE.")

    return "\n".join(lines)
