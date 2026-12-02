#!/usr/bin/env bash
# A/B harness: prefill and decode benchmarks for one or two server configs.
# The prefill proxy and tokenizer shim come from the HTS measurement stack.
set -euo pipefail

MODEL_DIR=${MODEL_DIR:?set MODEL_DIR}
VLLM_URL=${VLLM_URL:-http://127.0.0.1:8000}
VLLM_API_KEY=${VLLM_API_KEY:-EMPTY}
ARTIFACT_ROOT=${ARTIFACT_ROOT:-./artifacts}
BENCH_IMAGE=${BENCH_IMAGE:-nvcr.io/nvidia/tritonserver:24.12-py3-sdk}
MODES=${MODES:-prefill-8k prefill-32k decode}
CONCURRENCY=${CONCURRENCY:-1}
NUM_PROMPTS=${NUM_PROMPTS:-16}
REQUEST_COUNT=${REQUEST_COUNT:-16}
MEASUREMENT_INTERVAL=${MEASUREMENT_INTERVAL:-30000}

for mode in $MODES; do
  label="${1:-single}-${mode}"
  echo "==> $label"
  MODEL_DIR="$MODEL_DIR" VLLM_URL="$VLLM_URL" VLLM_API_KEY="$VLLM_API_KEY" \
  ARTIFACT_ROOT="$ARTIFACT_ROOT" GENAI_PERF_IMAGE="$BENCH_IMAGE" \
  CONCURRENCY="$CONCURRENCY" NUM_PROMPTS="$NUM_PROMPTS" \
  REQUEST_COUNT="$REQUEST_COUNT" MEASUREMENT_INTERVAL="$MEASUREMENT_INTERVAL" \
    bash vendor/hts/benchmarks/run_genai_perf.sh "$mode" "$label"
done

echo "Artifacts under $ARTIFACT_ROOT"
