#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cd "$GARAGE"
python run_benchmark.py --agents loopdrive --set prechallenge345 --slots "$@" --no-in-process -- --before_fixes
exec "$LOOPDRIVE_PYTHON" "$root/hugsim/summarize.py" \
  --config "$root/configs/hugsim.yaml" --data "$HUGSIM_DATA" --output "$HUGSIM_OUT"
