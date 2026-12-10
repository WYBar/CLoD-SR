#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 || $# -gt 4 ]]; then
  echo "Usage: $0 <scene_dir> <model_dir> [gpu_id] [scales]" >&2
  exit 2
fi

SCENE_DIR="$(realpath "$1")"
MODEL_DIR="$(realpath "$2")"
GPU_ID="${3:-0}"
SCALES="${4:-2,3.5,4,5.7,8}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

export CUDA_VISIBLE_DEVICES="${GPU_ID}"

cd "${REPO_ROOT}"
python render.py \
  --config configs/clod_x8.yaml \
  --source "${SCENE_DIR}" \
  --model "${MODEL_DIR}" \
  --iteration 30000 \
  --scales "${SCALES}" \
  --split test \
  --quiet
