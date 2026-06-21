"""hud_tasks.py — taskset for the SwarmCommand HUD environment.

Run locally:
    export HUD_API_KEY=...
    PYTHONPATH=. uv run --project swarm hud eval swarm/hud_tasks.py claude

Run all tasks:
    PYTHONPATH=. uv run --project swarm hud eval swarm/hud_tasks.py claude --all

Run programmatically (see hud_env.py module docstring).
"""

from hud import Taskset

from swarm.hud_env import command_swarm

def _task(slug: str, **kwargs):
    """Mint a task with an explicit slug to avoid HUD duplicate-slug errors."""
    t = command_swarm(**kwargs)
    return t.model_copy(update={"slug": slug})


# Prefix with _ so the scanner only picks up the TASKS Taskset, not individuals.

# Core task: defend-asset, clean conditions
_defend_clean = _task(
    "defend-clean",
    scenario_id="defend-asset",
    seed=42,
    battlefield_kwargs={},
)

# Stressed conditions: wind + moderate jamming
_defend_stressed = _task(
    "defend-wind-jam",
    scenario_id="defend-asset",
    seed=7,
    battlefield_kwargs={
        "wind_speed": 6.0,
        "wind_dir_rad": 0.785,
        "jam_duty_cycle": 0.25,
    },
)

# Drone-vs-drone, clean conditions
_drone_vs_drone = _task(
    "drone-vs-drone-clean",
    scenario_id="drone-vs-drone",
    seed=0,
    battlefield_kwargs={},
)

# GPS denial stress test
_defend_gps_denied = _task(
    "defend-gps-denied",
    scenario_id="defend-asset",
    seed=99,
    battlefield_kwargs={
        "gps_denial_level": 0.6,
        "attrition_inject_rate": 0.008,
    },
)

# Full TASKS object — used by `hud eval` and programmatic runners
TASKS = Taskset("swarm-commander", [
    _defend_clean,
    _defend_stressed,
    _drone_vs_drone,
    _defend_gps_denied,
])
