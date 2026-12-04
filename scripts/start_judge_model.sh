#!/usr/bin/env bash
set -euo pipefail

MODEL_PATH=/path/to/models/Qwen3.8-27B

NCCL_P2P_DISABLE=1 CUDA_VISIBLE_DEVICES=2,3 \
vllm serve ${MODEL_PATH} \
    --gpu-memory-utilization 0.9 \
    --tensor-parallel-size 2 \
    --data-parallel-size 1 \
    --host 127.0.0.1 \
    --port 8001 \
    --default-chat-template-kwargs '{"enable_thinking": false}' \
    --served-model-name judge-model