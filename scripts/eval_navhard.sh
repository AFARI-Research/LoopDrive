#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$root/.deps/navsim-navhard${PYTHONPATH:+:$PYTHONPATH}"
exec python -m navsim.planning.script.evaluate_loopdrive --config "$root/configs/navhard.yaml" "$@"
