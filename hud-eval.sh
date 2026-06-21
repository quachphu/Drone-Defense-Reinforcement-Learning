#!/bin/bash
# Wrapper: run hud eval using the swarm venv (avoids miniconda fastmcp conflict)
# Usage: ./hud-eval.sh swarm/hud_tasks.py claude [--all] [--group N]
cd "$(dirname "$0")"
export HUD_API_KEY="${HUD_API_KEY:-$(grep HUD_API_KEY .env 2>/dev/null | cut -d= -f2-)}"
export PYTHONPATH=.
exec uv run --project swarm hud eval "${@:-swarm/hud_env.py claude}"
