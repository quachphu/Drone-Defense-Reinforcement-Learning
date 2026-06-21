"""hud_leaderboard.py — Phase 5 (stretch): multi-model leaderboard via HUD Gateway.

Runs the same set of tasks against 2–3 different commander models and prints a
ranked table of mean reward per model.

Requirements:
    - HUD_API_KEY set (routes all models through inference.hud.ai — no separate API keys needed)
    - hud eval smoke test passing (Phase 3 done)

Usage:
    export HUD_API_KEY=your-key-here
    uv run --project swarm python swarm/hud_leaderboard.py
"""

from __future__ import annotations

import asyncio
import os

from hud.agents import create_agent
from hud.eval import LocalRuntime

MODELS = [
    "claude-sonnet-4-5",
    "gpt-5.4-mini",
]

TASKS_PATH = "swarm/hud_tasks.py"

# Each task runs 2x to see variance (group=2)
GROUP = 2


async def run_leaderboard() -> None:
    from hud import Taskset

    ts = Taskset.from_file(TASKS_PATH)
    runtime = LocalRuntime(TASKS_PATH)

    print("=== SWARMCOMMAND LEADERBOARD ===")
    print(f"Tasks: {len(ts)}  |  Rollouts per task: {GROUP}")
    print(f"Models: {', '.join(MODELS)}")
    print()

    results: list[tuple[str, float]] = []
    for model in MODELS:
        print(f"Running {model}...")
        agent = create_agent(model)
        try:
            job = await ts.run(agent, runtime=runtime, group=GROUP, max_concurrent=2)
            mean_reward = job.reward
            results.append((model, mean_reward))
            print(f"  mean reward: {mean_reward:.4f}")
        except Exception as exc:
            print(f"  ERROR: {exc}")
            results.append((model, -1.0))

    # Ranked table
    results.sort(key=lambda x: x[1], reverse=True)
    print()
    print("=== RANKED RESULTS ===")
    print(f"{'Rank':<6} {'Model':<30} {'Mean Reward':>12}")
    print("-" * 52)
    for rank, (model, reward) in enumerate(results, 1):
        if reward < 0:
            row = f"{rank:<6} {model:<30} {'ERROR':>12}"
        else:
            bar = "█" * int(reward * 20)
            row = f"{rank:<6} {model:<30} {reward:>12.4f}  {bar}"
        print(row)
    print()
    print("Traces viewable at: https://hud.ai (login with your HUD_API_KEY account)")


if __name__ == "__main__":
    if not os.environ.get("HUD_API_KEY"):
        print("ERROR: HUD_API_KEY not set. Run: export HUD_API_KEY=your-key-here")
        exit(1)
    asyncio.run(run_leaderboard())
