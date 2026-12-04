#!/bin/bash


set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MODEL_PATH='path/to/models/Qwen3.5-4B' \
EXPERIMENT_NAME="RAVO-VAD-4B" \
TRAINER_SAVE_FREQ=-1 \
DYNAMIC_TEACHER_ROLLOUT_N=8 \
CONTRASTIVE_NEGATIVE_MODE="vad-degraded" \
COMBINE_VAD=True \
bash "$SCRIPT_DIR/run_ravo.sh"