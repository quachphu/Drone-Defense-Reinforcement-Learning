"""hud_modal_batch.py — Modal parallel batch runner for SwarmCommand.

Runs many episodes across randomized BattlefieldConfig combinations and
produces a CSV + simple ASCII chart of success rate vs. condition.

Usage:
    # One-time setup: create Modal secret with HUD_API_KEY if needed
    modal secret create swarm-secrets HUD_API_KEY=<key>

    # Run the batch locally (smoke test, no Modal containers)
    modal run swarm/hud_modal_batch.py --local

    # Run on Modal (parallel containers)
    modal run swarm/hud_modal_batch.py

    # Run with a specific commander model (uses HUD gateway)
    modal run swarm/hud_modal_batch.py --model claude-sonnet-4-5

Design:
  - Each Modal Function call is one independent episode (one BattlefieldConfig combo).
  - No GPU: SwarmEnv is pure numpy point-mass physics; CPU is sufficient.
  - Secrets: HUD_API_KEY and any LLM provider key via modal.Secret.
  - The scripted baseline (no LLM commander) is run as a comparison batch.
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import asdict, dataclass
from typing import Any

import modal

# ── Modal app ─────────────────────────────────────────────────────────────────
app = modal.App("swarm-commander-batch")

# Build container image from the swarm package's actual pinned dependencies.
# Python 3.12 matches swarm/pyproject.toml: requires-python = ">=3.12,<3.13"
_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch>=2.4",
        "numpy>=1.26",
        "gymnasium>=0.29",
        "pettingzoo>=1.24",
        "onnx>=1.16",
        "onnxruntime>=1.18",
        "hud-python",
        "fastmcp",
    )
    .env({"PYTHONPATH": "/app"})
    .add_local_dir(
        local_path="swarm",
        remote_path="/app/swarm",
        copy=True,
    )
)

# Secrets: HUD_API_KEY for gateway routing (and trace upload).
# Create on Modal: modal secret create swarm-secrets HUD_API_KEY=...
# If the secret doesn't exist yet, the batch still works for scripted-only runs.
_secrets = []
try:
    _secrets = [modal.Secret.from_name("swarm-secrets")]
except Exception:
    pass


# ── Battlefield parameter space ────────────────────────────────────────────────

@dataclass
class BatchConfig:
    """One episode's configuration: scenario + battlefield parameters."""
    scenario_id: str
    seed: int
    wind_speed: float = 0.0
    wind_dir_rad: float = 0.0
    gps_denial_level: float = 0.0
    jam_duty_cycle: float = 0.0
    attrition_inject_rate: float = 0.0
    battery_envelope_sec: float = 280.0
    label: str = ""  # human-readable condition label


@dataclass
class EpisodeResult:
    config: BatchConfig
    task_score: float
    primary_metric: str
    primary_value: float
    coverage: float
    n_alive: int
    error: str | None = None


def _make_sweep() -> list[BatchConfig]:
    """Generate the parameter sweep grid for Act 2."""
    configs: list[BatchConfig] = []
    seed_base = 1000

    # Baseline: clean conditions
    for seed_off in range(5):
        configs.append(BatchConfig(
            scenario_id="defend-asset",
            seed=seed_base + seed_off,
            label="clean",
        ))

    # Wind stress
    for wind_speed, seed_off in [(4.0, 0), (8.0, 1), (12.0, 2)]:
        configs.append(BatchConfig(
            scenario_id="defend-asset",
            seed=seed_base + 100 + seed_off,
            wind_speed=wind_speed,
            wind_dir_rad=0.785,
            label=f"wind_{wind_speed:.0f}",
        ))

    # GPS denial
    for gps_level, seed_off in [(0.3, 0), (0.6, 1), (0.9, 2)]:
        configs.append(BatchConfig(
            scenario_id="defend-asset",
            seed=seed_base + 200 + seed_off,
            gps_denial_level=gps_level,
            label=f"gps_{gps_level:.1f}",
        ))

    # EW jamming
    for jam, seed_off in [(0.2, 0), (0.5, 1), (0.8, 2)]:
        configs.append(BatchConfig(
            scenario_id="defend-asset",
            seed=seed_base + 300 + seed_off,
            jam_duty_cycle=jam,
            label=f"jam_{jam:.1f}",
        ))

    # Attrition
    for atr, seed_off in [(0.005, 0), (0.015, 1), (0.03, 2)]:
        configs.append(BatchConfig(
            scenario_id="defend-asset",
            seed=seed_base + 400 + seed_off,
            attrition_inject_rate=atr,
            label=f"atr_{atr:.3f}",
        ))

    # Combined stress
    configs.append(BatchConfig(
        scenario_id="defend-asset",
        seed=seed_base + 500,
        wind_speed=6.0,
        gps_denial_level=0.4,
        jam_duty_cycle=0.3,
        attrition_inject_rate=0.01,
        label="combined_stress",
    ))

    return configs


# ── Modal function: one episode ────────────────────────────────────────────────

@app.function(
    image=_image,
    timeout=120,
    retries=1,
    secrets=_secrets,
)
def run_episode(cfg_dict: dict[str, Any]) -> dict[str, Any]:
    """Run one episode with the scripted policy (baseline, no LLM commander).

    This is the comparison baseline for Act 2. The LLM-commanded results come
    from the HUD eval run (Phase 3); we compare those against this scripted
    baseline across the same BattlefieldConfig sweep.
    """
    import sys
    sys.path.insert(0, "/app")

    import numpy as np
    import torch

    from swarm.commander.command_executor import CommandState, apply_commands
    from swarm.env_config import BattlefieldConfig, EWConfig, LogisticsConfig, WeatherConfig
    from swarm.eval import ScriptedPolicy
    from swarm.scenarios import make_scenario_env

    cfg = BatchConfig(**cfg_dict)

    try:
        # Build BattlefieldConfig
        battlefield = BattlefieldConfig(
            weather=WeatherConfig(
                wind_speed=cfg.wind_speed,
                wind_dir_rad=cfg.wind_dir_rad,
            ),
            ew=EWConfig(
                gps_denial_level=cfg.gps_denial_level,
                jam_duty_cycle=cfg.jam_duty_cycle,
            ),
            logistics=LogisticsConfig(
                attrition_inject_rate=cfg.attrition_inject_rate,
                battery_envelope_sec=cfg.battery_envelope_sec,
            ),
        )

        env = make_scenario_env(cfg.scenario_id, battlefield=battlefield, seed=cfg.seed)
        scripted = ScriptedPolicy(env)
        state = CommandState()  # no commander overrides in baseline

        obs = env.reset(seed=cfg.seed)
        done = False
        info: dict[str, Any] = {"task_score": 0.0, "coverage": 0.0}
        while not done:
            with torch.no_grad():
                base_actions = scripted(torch.from_numpy(obs)).numpy().astype(np.float32)
            actions = apply_commands(obs, base_actions, state, env)
            obs, _, dones, info = env.step(actions)
            done = bool(dones.any())

        result = EpisodeResult(
            config=cfg,
            task_score=float(info.get("task_score", 0.0)),
            primary_metric=str(info.get("primary_metric", "task_score")),
            primary_value=float(info.get("primary_value", info.get("task_score", 0.0))),
            coverage=float(info.get("coverage", 0.0)),
            n_alive=int(info.get("n_alive", env.n)),
        )
        return asdict(result)

    except Exception as exc:
        result = EpisodeResult(
            config=cfg,
            task_score=0.0,
            primary_metric="task_score",
            primary_value=0.0,
            coverage=0.0,
            n_alive=0,
            error=str(exc),
        )
        return asdict(result)


# ── Local entrypoint ───────────────────────────────────────────────────────────

@app.local_entrypoint()
def main(
    local: bool = False,
    model: str = "",
    output: str = "swarm/batch_results.json",
):
    """Run the parameter sweep and produce a results file + ASCII chart.

    Args:
        local: If True, run episode batches inline (no Modal containers).
        model: If set, use this HUD gateway model as commander (stretch).
        output: Path to write the results JSON.
    """
    configs = _make_sweep()
    print(f"Running {len(configs)} episodes across {len(set(c.label for c in configs))} conditions...")

    cfg_dicts = [asdict(c) for c in configs]

    if local:
        results_raw = [run_episode.local(d) for d in cfg_dicts]
    else:
        results_raw = list(run_episode.map(
            cfg_dicts,
            order_outputs=True,
            return_exceptions=True,
        ))

    # Parse results
    results: list[EpisodeResult] = []
    for r in results_raw:
        if isinstance(r, Exception):
            print(f"  ERROR: {r}")
            continue
        results.append(EpisodeResult(
            config=BatchConfig(**r["config"]),
            task_score=r["task_score"],
            primary_metric=r["primary_metric"],
            primary_value=r["primary_value"],
            coverage=r["coverage"],
            n_alive=r["n_alive"],
            error=r.get("error"),
        ))

    # Save raw results
    with open(output, "w") as f:
        json.dump([asdict(r) for r in results], f, indent=2)
    print(f"Results saved to {output}")

    # Build summary: mean task_score per condition label
    from collections import defaultdict
    label_scores: dict[str, list[float]] = defaultdict(list)
    for r in results:
        if r.error is None:
            label_scores[r.config.label].append(r.task_score)

    print("\n=== SCRIPTED BASELINE: Task Score by Condition ===")
    print(f"{'Condition':<25} {'Mean Score':>10}  {'N':>4}  Bar")
    print("-" * 60)
    for label in sorted(label_scores):
        scores = label_scores[label]
        mean = sum(scores) / len(scores)
        bar_len = int(mean * 30)
        bar = "█" * bar_len + "░" * (30 - bar_len)
        print(f"{label:<25} {mean:>10.3f}  {len(scores):>4}  {bar}")

    print()
    print("To compare LLM commander vs scripted baseline:")
    print("  1. Run: hud eval swarm/hud_tasks.py claude --all  (produces HUD traces)")
    print("  2. Read traces from HUD dashboard or via hud.Job API")
    print("  3. Compare mean reward per condition label")


if __name__ == "__main__":
    # Allow direct execution: python swarm/hud_modal_batch.py --local
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--local", action="store_true")
    parser.add_argument("--model", default="")
    parser.add_argument("--output", default="swarm/batch_results.json")
    args = parser.parse_args()
    with app.run():
        main(local=args.local, model=args.model, output=args.output)
