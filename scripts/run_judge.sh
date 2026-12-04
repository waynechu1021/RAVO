#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
EVAL_DIR="${PROJECT_ROOT}/eval"
DATA_DIR="${PROJECT_ROOT}/eval/data"
RESULTS_DIR="${PROJECT_ROOT}/eval_results"
mkdir -p "${RESULTS_DIR}"
cd "${RESULTS_DIR}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

JUDGE_API_BASE="${JUDGE_API_BASE:-http://localhost:8001/v1/}"
JUDGE_API_KEY="${JUDGE_API_KEY:-}"
JUDGE_MODEL="${JUDGE_MODEL:-judge-model}"
JUDGE_MAX_TOKENS="${JUDGE_MAX_TOKENS:-2048}"
MODEL_NAME="${MODEL_NAME:-RAVO-4B}"
SEED="${SEED:-42}"
BENCHMARK="${BENCHMARK:-vstar,zoombench,hrbench-4k,hrbench-8k,mme-realworld-cn,mme-realworld}"
SCORING_MODE="${SCORING_MODE:-robust}"

declare -A BENCHMARK_JSON_MAP=(
  [zoombench]="zoombench.json"
  [vstar]="vstar.json"
  [hrbench-4k]="hr_bench_4k.json"
  [hrbench-8k]="hr_bench_8k.json"
  [mme-realworld]="MME_RealWorld.json"
  [mme-realworld-cn]="MME_RealWorld_CN.json"
  [mme-realworld-lite]="MME_RealWorld_Lite.json"
  [mmstar]="mmstar.json"
  [pope]="POPE.json"
  [pope_adv]="POPE_adv.json"
  [pope_pop]="POPE_pop.json"
  [pope_random]="POPE_random.json"
  [cv-bench]="cv_bench.json"
  [mmvp]="mmvp.json"
  [visualprobe]="visualprobe.json"
)

IFS=',' read -r -a BENCHMARKS_TO_RUN <<< "${BENCHMARK}"
model_tag="${MODEL_NAME}_seed${SEED}"

for bench in "${BENCHMARKS_TO_RUN[@]}"; do
  bench="$(echo "${bench}" | xargs)"
  [[ -z "${bench}" ]] && continue

  bench_json="${BENCHMARK_JSON_MAP[$bench]:-}"
  answer_path="${PROJECT_ROOT}/eval_results/model_answer/${bench}/${model_tag}_answer.jsonl"
  judge_json="${PROJECT_ROOT}/eval_results/judge/${bench}/${model_tag}_answer.jsonl"
  if [[ -z "${bench_json}" ]]; then
    echo "ERROR: Unsupported benchmark: ${bench}"
    exit 1
  fi
  if [[ ! -f "${answer_path}" ]]; then
    echo "SKIP: ${answer_path} not found"
    continue
  fi

  echo "========== ${bench} =========="
  python3 "${EVAL_DIR}/judge_qwenlm.py" \
    --benchmark "${bench}" \
    --model "${model_tag}" \
    --api_base "${JUDGE_API_BASE}" \
    --api_key "${JUDGE_API_KEY}" \
    --judge_model "${JUDGE_MODEL}" \
    --judge_max_tokens "${JUDGE_MAX_TOKENS}" \
    --scoring_mode "${SCORING_MODE}"

  python3 "${EVAL_DIR}/cal_acc.py" \
    --benchmark "${bench}" \
    --judge_json "${judge_json}" \
    --benchmark_json "${DATA_DIR}/${bench_json}"
done
