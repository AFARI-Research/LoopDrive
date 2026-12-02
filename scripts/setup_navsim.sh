#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
deps="$root/.deps"

checkout() {
  local path="$1" url="$2" commit="$3"
  if [[ ! -d "$path/.git" ]]; then
    git init -q "$path"
  fi
  git -C "$path" fetch -q --depth 1 "$url" "$commit"
  git -C "$path" checkout -q --detach FETCH_HEAD
}

navtest="$deps/navsim-navtest"
navhard="$deps/navsim-navhard"
upstream=https://github.com/autonomousvision/navsim.git
mkdir -p "$deps"
checkout "$navtest" "$upstream" 0811876c274e8b058ab2be9b3dcd4d37bd23f177
checkout "$navhard" "$upstream" 359c7f72304bfa8273e754224a213d3751bd2340

# Keep the model and numerical package pins from environment.yml.
grep -Eiv '^(torch|torchvision|pytorch-lightning|timm|numpy|hydra-core|opencv-python)(==|$)' \
  "$navtest/requirements.txt" > "$deps/requirements.txt"
python -m pip install -r "$deps/requirements.txt"
python -m pip install --no-deps -e "$navtest"

for checkout in "$navtest" "$navhard"; do
  cp -R "$root/navsim/." "$checkout/navsim/"
done
