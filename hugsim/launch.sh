#!/usr/bin/env bash
set -euo pipefail
garage="$(cd "$(dirname "$0")/../.." && pwd)"
episode="$(realpath -m "$2")"
export PYTHONPATH="$garage:$LOOPDRIVE_NAVSIM_ROOT:$LOOPDRIVE_NAVSIM_ROOT/nuplan-devkit"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-$1}"
cd "$garage"
exec "${LOOPDRIVE_PYTHON:-python}" -m agents._navsim.run --agent loopdrive --output "$episode"
