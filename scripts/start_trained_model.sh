#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
MODEL_PATH="${MODEL_PATH:-${PROJECT_ROOT}/checkpoints/RAVO-4B/global_step_130}"


CUDA_VISIBLE_DEVICES=0,1 vllm serve "${MODEL_PATH}" \
    --gpu-memory-utilization 0.85 \
    --tensor-parallel-size 2 \
    --served-model-name RAVO-4B \
    --port 8000
