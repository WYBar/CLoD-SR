#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 3 || $# -gt 4 ]]; then
  echo "Usage: $0 <scene_dir> <pseudo_dir> <output_dir> [gpu_id]" >&2
  exit 2
fi

SCENE_DIR="$(realpath "$1")"
PSEUDO_DIR="$(realpath "$2")"
OUTPUT_DIR="$(realpath -m "$3")"
GPU_ID="${4:-0}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BASE_IMAGES_SUBDIR_TPL="images_{scale}x"
EVAL_IMAGES_SUBDIR_TPL=""

if [[ -f "${SCENE_DIR}/transforms_train.json" && ! -d "${SCENE_DIR}/sparse" ]]; then
  BASE_IMAGES_SUBDIR_TPL="train_{scale}x"
  EVAL_IMAGES_SUBDIR_TPL="test_rgb_{scale}x"
fi

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

cd "${REPO_ROOT}"
TRAIN_ARGS=(
  python train.py
  --config configs/clod_x4.yaml
  --source "${SCENE_DIR}"
  --pseudo "${PSEUDO_DIR}"
  --output "${OUTPUT_DIR}"
)
if [[ -n "${EVAL_IMAGES_SUBDIR_TPL}" ]]; then
  TRAIN_ARGS+=(
    --set "data.image_template=${BASE_IMAGES_SUBDIR_TPL}"
    --set "data.evaluation_template=${EVAL_IMAGES_SUBDIR_TPL}"
  )
fi
"${TRAIN_ARGS[@]}"
