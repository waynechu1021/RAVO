#!/usr/bin/env bash
set -euo pipefail

export MKL_SERVICE_FORCE_INTEL=1

API_BASE="${API_BASE:-http://localhost:8000/v1/}"
OPENAI_MODEL_ID="${OPENAI_MODEL_ID:-RAVO-4B}"
JUDGE_API_BASE="${JUDGE_API_BASE:-http://localhost:8001/v1/}"
JUDGE_MODEL="${JUDGE_MODEL:-judge-model}"
BENCHMARK="${BENCHMARK:-vstar,zoombench,hrbench-4k,hrbench-8k,mme-realworld-cn,mme-realworld}"

API_KEY="${OPENAI_API_KEY:-EMPTY}"
MODEL_NAME="${MODEL_NAME:-${OPENAI_MODEL_ID//\//}}"

SEED="${SEED:-42}"
MAX_TOKENS="${MAX_TOKENS:-32768}"
MAX_RETRIES="${MAX_RETRIES:-3}"
PARALLEL_WORKERS="${PARALLEL_WORKERS:-256}"
ENABLE_THINKING="${ENABLE_THINKING:-False}"

JUDGE_API_KEY="${JUDGE_API_KEY:-}"
JUDGE_MODEL_PATH="${JUDGE_MODEL_PATH:-}"
JUDGE_MAX_TOKENS="${JUDGE_MAX_TOKENS:-2048}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
EVAL_DIR="${PROJECT_ROOT}/eval"
DATA_DIR="${EVAL_DIR}/data"
RESULTS_DIR="${PROJECT_ROOT}/eval_results"
OUT_DIR="${RESULTS_DIR}/model_answer"
mkdir -p "${RESULTS_DIR}"
cd "${RESULTS_DIR}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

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

run_single_benchmark() {
  local bench="$1"
  local bench_json="${BENCHMARK_JSON_MAP[$bench]:-}"
  if [[ -z "${bench_json}" ]]; then
    echo "ERROR: Unsupported benchmark: ${bench}"
    exit 1
  fi

  echo "=========================================="
  echo "Benchmark: ${bench}"
  echo "API base: ${API_BASE}"
  echo "Model: ${OPENAI_MODEL_ID}"
  echo "=========================================="

  local model_tag="${MODEL_NAME}_seed${SEED}"

  echo "[1/4] Preparing data..."
  python3 "${EVAL_DIR}/prepare_data.py" --benchmark "${bench}" --data_dir "${DATA_DIR}"

  echo "[2/4] Running grounding inference..."
  local -a infer_args=(
    --benchmark "${bench}"
    --benchmark_json "${DATA_DIR}/${bench_json}"
    --out_dir "${OUT_DIR}"
    --model_name "${model_tag}"
    --seed "${SEED}"
    --api_base "${API_BASE}"
    --api_key "${API_KEY}"
    --model_id "${OPENAI_MODEL_ID}"
    --max_tokens "${MAX_TOKENS}"
    --max_retries "${MAX_RETRIES}"
    --parallel_workers "${PARALLEL_WORKERS}"
  )
  [[ -n "${ENABLE_THINKING}" ]] && infer_args+=(--enable_thinking "${ENABLE_THINKING}")
  python3 "${EVAL_DIR}/infer.py" "${infer_args[@]}"

  echo "[3/4] Running judge..."
  local -a judge_args=()
  [[ -n "${JUDGE_API_BASE}" ]] && judge_args+=(--api_base "${JUDGE_API_BASE}")
  [[ -n "${JUDGE_API_KEY}" ]] && judge_args+=(--api_key "${JUDGE_API_KEY}")
  [[ -n "${JUDGE_MODEL}" ]] && judge_args+=(--judge_model "${JUDGE_MODEL}")
  [[ -n "${JUDGE_MODEL_PATH}" ]] && judge_args+=(--judge_model_path "${JUDGE_MODEL_PATH}")
  [[ -n "${JUDGE_MAX_TOKENS}" ]] && judge_args+=(--judge_max_tokens "${JUDGE_MAX_TOKENS}")

  local judge_json="${RESULTS_DIR}/judge/${bench}/${model_tag}_answer.jsonl"
  python3 "${EVAL_DIR}/judge_qwenlm.py" \
    --benchmark "${bench}" \
    --model "${model_tag}" \
    "${judge_args[@]}"

  echo "[4/4] Calculating accuracy..."
  python3 "${EVAL_DIR}/cal_acc.py" \
    --benchmark "${bench}" \
    --judge_json "${judge_json}" \
    --benchmark_json "${DATA_DIR}/${bench_json}"

  echo "Done: ${bench}"
}

echo "Benchmarks to run: ${BENCHMARKS_TO_RUN[*]}"
total="${#BENCHMARKS_TO_RUN[@]}"
for idx in "${!BENCHMARKS_TO_RUN[@]}"; do
  bench="$(echo "${BENCHMARKS_TO_RUN[$idx]}" | xargs)"
  [[ -z "${bench}" ]] && continue
  echo
  echo "########## [$((idx + 1))/${total}] ${bench} ##########"
  run_single_benchmark "${bench}"
done
