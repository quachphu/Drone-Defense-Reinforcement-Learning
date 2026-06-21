"""command_executor.py — translates LLM commander tool calls into swarm behavior.

Each function here is called by the FastMCP tool server in hud_env.py.
They modify the shared CommandState object, which the SwarmRunner loop reads on
each step to bias the scripted policy's target assignment.

Design: we do NOT override the trained/scripted policy's continuous actions.
Instead, we update "soft preferences" that the policy-compatible wrapper applies:
  - assign_target sets a preferred target for a given agent (it steers toward that
    hostile/objective instead of the nearest one)
  - set_formation biases spawn/spread of the whole swarm
  - hold_position marks an agent as frozen (zero action)
  - retreat marks an agent to move toward the asset/origin
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Literal


Formation = Literal["spread", "ring", "converge", "default"]


@dataclass
class CommandState:
    """Shared mutable state read by the SwarmRunner on every episode step.

    Thread-safe: uses a simple lock. The MCP tool handlers write; the
    SwarmRunner loop reads. All mutation goes through the helper methods below.
    """

    formation: Formation = "default"
    target_assignments: dict[int, int] = field(default_factory=dict)  # agent_id → hostile_id
    held_agents: set[int] = field(default_factory=set)
    retreating_agents: set[int] = field(default_factory=set)
    command_log: list[str] = field(default_factory=list)

    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def assign_target(self, agent_id: int, hostile_id: int) -> str:
        with self._lock:
            self.held_agents.discard(agent_id)
            self.retreating_agents.discard(agent_id)
            self.target_assignments[agent_id] = hostile_id
            msg = f"Drone {agent_id} assigned to intercept hostile {hostile_id}."
            self.command_log.append(msg)
            return msg

    def set_formation(self, formation_type: str) -> str:
        if formation_type not in ("spread", "ring", "converge", "default"):
            return f"Unknown formation '{formation_type}'. Valid: spread, ring, converge, default."
        with self._lock:
            self.formation = formation_type  # type: ignore[assignment]
            msg = f"Formation set to '{formation_type}'."
            self.command_log.append(msg)
            return msg

    def hold_position(self, agent_id: int) -> str:
        with self._lock:
            self.held_agents.add(agent_id)
            self.target_assignments.pop(agent_id, None)
            self.retreating_agents.discard(agent_id)
            msg = f"Drone {agent_id} holding position."
            self.command_log.append(msg)
            return msg

    def retreat(self, agent_id: int) -> str:
        with self._lock:
            self.retreating_agents.add(agent_id)
            self.held_agents.discard(agent_id)
            self.target_assignments.pop(agent_id, None)
            msg = f"Drone {agent_id} retreating to base."
            self.command_log.append(msg)
            return msg

    def request_status(self) -> str:
        with self._lock:
            parts = [
                f"Formation: {self.formation}",
                f"Target assignments: {dict(self.target_assignments)}",
                f"Held: {sorted(self.held_agents)}",
                f"Retreating: {sorted(self.retreating_agents)}",
                f"Recent commands: {self.command_log[-5:]}",
            ]
            return "\n".join(parts)

    def reset(self) -> None:
        with self._lock:
            self.formation = "default"
            self.target_assignments.clear()
            self.held_agents.clear()
            self.retreating_agents.clear()
            self.command_log.clear()


def apply_commands(
    obs: "np.ndarray",  # noqa: F821
    base_actions: "np.ndarray",  # noqa: F821
    state: CommandState,
    env,
) -> "np.ndarray":  # noqa: F821
    """Apply commander overrides on top of the scripted/policy actions.

    Args:
        obs: Current observation (n_agents, obs_dim).
        base_actions: Actions from ScriptedPolicy (n_agents, 2).
        state: Current CommandState.
        env: The SwarmEnv instance (for accessing pos, alive, etc.).

    Returns:
        Modified actions array (n_agents, 2), same shape as base_actions.
    """
    import numpy as np

    actions = base_actions.copy()
    n = obs.shape[0]

    with state._lock:
        held = frozenset(state.held_agents)
        retreating = frozenset(state.retreating_agents)
        assignments = dict(state.target_assignments)
        formation = state.formation

    for i in range(n):
        if not env.alive[i]:
            continue

        # Hold position: zero action
        if i in held:
            actions[i] = np.zeros(2, dtype=np.float32)
            continue

        # Retreat: steer toward world origin (asset or base is at ~[0,0])
        if i in retreating:
            own_pos = env.pos[i]
            to_base = -own_pos  # origin at [0,0]
            nrm = np.linalg.norm(to_base)
            if nrm > 0.1:
                actions[i] = (to_base / nrm).astype(np.float32)
            continue

        # Assigned target: steer toward assigned hostile's last-known position
        if i in assignments:
            hostile_id = assignments[i]
            target_pos = _get_hostile_pos(env, hostile_id)
            if target_pos is not None:
                delta = target_pos[:2] - env.pos[i]
                nrm = np.linalg.norm(delta)
                if nrm > 0.1:
                    actions[i] = (delta / nrm).astype(np.float32)
            continue

        # Formation modifier: bias spread/ring/converge on top of base action
        if formation == "spread":
            # Keep base action but add small push away from swarm centroid
            live = env.alive
            if live.sum() > 1:
                centroid = env.pos[live].mean(axis=0)
                away = env.pos[i] - centroid
                nrm = np.linalg.norm(away)
                if nrm > 0.01:
                    spread_bias = (away / nrm).astype(np.float32) * 0.4
                    combined = actions[i] + spread_bias
                    nrm2 = np.linalg.norm(combined)
                    if nrm2 > 0:
                        actions[i] = combined / nrm2
        elif formation == "converge":
            # Pull toward centroid
            live = env.alive
            if live.sum() > 1:
                centroid = env.pos[live].mean(axis=0)
                toward = centroid - env.pos[i]
                nrm = np.linalg.norm(toward)
                if nrm > 0.1:
                    actions[i] = (toward / nrm * 0.6 + actions[i] * 0.4).astype(np.float32)
                    nrm2 = np.linalg.norm(actions[i])
                    if nrm2 > 0:
                        actions[i] = actions[i] / nrm2
        elif formation == "ring":
            # Orbit around world center at radius ~world_half * 0.4
            RING_R = env.world_half * 0.4
            theta_i = (2 * np.pi * i) / n
            target_ring = np.array([RING_R * np.cos(theta_i), RING_R * np.sin(theta_i)], dtype=np.float32)
            delta = target_ring - env.pos[i]
            nrm = np.linalg.norm(delta)
            if nrm > 0.1:
                actions[i] = (delta / nrm).astype(np.float32)

    return actions


def _get_hostile_pos(env, hostile_id: int):
    """Return the world-space position of a hostile, or None if not found."""
    import numpy as np

    # SwarmEnv stores hostile_pos for task scenarios
    if hasattr(env, "hostile_pos") and env.hostile_pos is not None:
        hp = np.asarray(env.hostile_pos)
        if hp.ndim == 2 and hostile_id < hp.shape[0]:
            return hp[hostile_id]
    # defend-asset: inbound hostiles stored separately
    if hasattr(env, "inbound_hostiles") and env.inbound_hostiles is not None:
        ih = env.inbound_hostiles
        if hostile_id < len(ih):
            return np.asarray(ih[hostile_id]["pos"])
    return None
