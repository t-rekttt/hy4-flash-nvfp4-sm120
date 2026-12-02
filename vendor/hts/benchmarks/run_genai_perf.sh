#!/usr/bin/env bash
# Run NVIDIA GenAI-Perf from its official Triton SDK image. This client image is
# separate from the vLLM serving image and is pulled from NVIDIA NGC on demand.
set -euo pipefail

MODE=${1:?usage: run_genai_perf.sh prefill-8k|prefill-32k|decode|code-1|code-1000 LABEL}
LABEL=${2:?usage: run_genai_perf.sh prefill-8k|prefill-32k|decode LABEL}
VLLM_URL=${VLLM_URL:-http://127.0.0.1:8000}
MODEL_DIR=${MODEL_DIR:?set MODEL_DIR to the downloaded checkpoint/tokenizer directory}
VLLM_API_KEY=${VLLM_API_KEY:?set VLLM_API_KEY for the running vLLM server}
ARTIFACT_ROOT=${ARTIFACT_ROOT:-./artifacts/genai-perf}
GENAI_PERF_IMAGE=${GENAI_PERF_IMAGE:-nvcr.io/nvidia/tritonserver:24.12-py3-sdk}
CONCURRENCY=${CONCURRENCY:-1}
[[ $CONCURRENCY =~ ^[1-9][0-9]*$ ]] || { echo 'CONCURRENCY must be a positive integer' >&2; exit 2; }
DEFAULT_REQUEST_COUNT=$((2 * CONCURRENCY))
if (( DEFAULT_REQUEST_COUNT < 6 )); then DEFAULT_REQUEST_COUNT=6; fi
NUM_PROMPTS=${NUM_PROMPTS:-$DEFAULT_REQUEST_COUNT}
REQUEST_COUNT=${REQUEST_COUNT:-$DEFAULT_REQUEST_COUNT}
WARMUP_REQUEST_COUNT=${WARMUP_REQUEST_COUNT:-0}
MEASUREMENT_INTERVAL=${MEASUREMENT_INTERVAL:-30000}
RANDOM_SEED=${RANDOM_SEED:-20261121}

case "$MODE" in
  prefill-8k) INPUT_TOKENS=8192; OUTPUT_TOKENS=1 ;;
  prefill-32k) INPUT_TOKENS=32768; OUTPUT_TOKENS=1 ;;
  decode) INPUT_TOKENS=512; OUTPUT_TOKENS=1000 ;;
  code-1) INPUT_TOKENS=0; OUTPUT_TOKENS=1 ;;
  code-1000) INPUT_TOKENS=0; OUTPUT_TOKENS=1000 ;;
  *) echo "unsupported mode: $MODE" >&2; exit 2 ;;
esac

PROMPT_FILE=${PROMPT_FILE:-}
if [[ "$MODE" == code-* ]]; then
  [[ -n "$PROMPT_FILE" && -f "$PROMPT_FILE" ]] || { echo "code-* mode requires PROMPT_FILE pointing to JSONL containing one {\"text\": \"...\"} prompt per line" >&2; exit 2; }
  PROMPT_FILE=$(cd "$(dirname "$PROMPT_FILE")" && pwd)/$(basename "$PROMPT_FILE")
  CACHE_SALT=${CACHE_SALT:-$(openssl rand -hex 32)}
  EXTRA_INPUTS=$(printf '{"temperature":0,"ignore_eos":true,"cache_salt":"%s","chat_template_kwargs":{"reasoning_effort":"no_think"}}' "$CACHE_SALT")
else
  EXTRA_INPUTS='{"temperature":0,"ignore_eos":true,"chat_template_kwargs":{"reasoning_effort":"no_think"}}'
fi

case "$NUM_PROMPTS:$REQUEST_COUNT:$WARMUP_REQUEST_COUNT:$MEASUREMENT_INTERVAL:$CONCURRENCY:$RANDOM_SEED" in
  *[!0-9:]*|:*|*:) echo "benchmark counts, interval, and random seed must be integers" >&2; exit 2 ;;
esac

if (( 10#$REQUEST_COUNT < CONCURRENCY )); then
  echo "REQUEST_COUNT must be at least CONCURRENCY" >&2
  exit 2
fi

OUT="$ARTIFACT_ROOT/$LABEL"
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
MODEL_DIR=$(cd "$MODEL_DIR" && pwd)
TOKENIZER_CONFIG_TMP=$(mktemp)
PROMPT_MOUNT_ARGS=()
INPUT_ARGS=(--synthetic-input-tokens-mean "$INPUT_TOKENS" --synthetic-input-tokens-stddev 0)
if [[ "$MODE" == code-* ]]; then
  PROMPT_MOUNT_ARGS=(--volume "$PROMPT_FILE:/prompts.jsonl:ro")
  INPUT_ARGS=(--input-file /prompts.jsonl)
fi
PROXY_PID=
cleanup() {
  if [[ -n "$PROXY_PID" ]]; then
    kill "$PROXY_PID" 2>/dev/null || true
    wait "$PROXY_PID" 2>/dev/null || true
  fi
  rm -f "$TOKENIZER_CONFIG_TMP"
}
trap cleanup EXIT
if [[ "$MODE" == prefill-* ]]; then
  CACHE_HELPER="$(dirname "${BASH_SOURCE[0]}")/uncached_prefill.cjs"
  PROXY_PORT=${PREFILL_PROXY_PORT:-18977}
  HY4_PROXY_KEY="$VLLM_API_KEY" HY4_PROXY_UPSTREAM="$VLLM_URL" HY4_PROXY_PORT="$PROXY_PORT" \
    node "$CACHE_HELPER" proxy "$MODE" &
  PROXY_PID=$!
  VLLM_URL="http://127.0.0.1:$PROXY_PORT"
  for attempt in {1..30}; do
    kill -0 "$PROXY_PID"
    if curl -fsS --max-time 2 "$VLLM_URL/metrics" > "$OUT/metrics-before.txt" 2>/dev/null; then
      break
    fi
    sleep 1
  done
  test -s "$OUT/metrics-before.txt"
fi

# The 24.12 SDK's Transformers predates TokenizersBackend. Keep the checkpoint's
# tokenizer.json and token definitions unchanged, exposing that same fast
# tokenizer through the compatible PreTrainedTokenizerFast API.
sed -E 's/"tokenizer_class"[[:space:]]*:[[:space:]]*"TokenizersBackend"/"tokenizer_class": "PreTrainedTokenizerFast"/' \
  "$MODEL_DIR/tokenizer_config.json" > "$TOKENIZER_CONFIG_TMP"

docker run --rm --network host \
  --volume "$MODEL_DIR:/model:ro" \
  --volume "$TOKENIZER_CONFIG_TMP:/model/tokenizer_config.json:ro" \
  "${PROMPT_MOUNT_ARGS[@]}" \
  --volume "$OUT:/artifacts" \
  --env VLLM_API_KEY \
  --entrypoint /bin/bash \
  "$GENAI_PERF_IMAGE" -ec '
    perf_analyzer_bin=$(command -v perf_analyzer)
    cp "$perf_analyzer_bin" /tmp/perf_analyzer.real
    cat > /tmp/perf_analyzer <<'\''WRAPPER'\''
#!/bin/sh
exec /tmp/perf_analyzer.real -H "Authorization: Bearer ${VLLM_API_KEY}" -H "Accept: text/event-stream" "$@"
WRAPPER
    chmod 0555 /tmp/perf_analyzer
    PATH="/tmp:$PATH" genai-perf profile "$@"
  ' profile \
  --model hy4-flash \
  --service-kind openai \
  --endpoint-type chat \
  --url "$VLLM_URL" \
  --streaming \
  --tokenizer /model \
  --num-prompts "$NUM_PROMPTS" \
  --request-count "$REQUEST_COUNT" \
  --warmup-request-count "$WARMUP_REQUEST_COUNT" \
  --measurement-interval "$MEASUREMENT_INTERVAL" \
  --random-seed "$RANDOM_SEED" \
  "${INPUT_ARGS[@]}" \
  --output-tokens-mean "$OUTPUT_TOKENS" \
  --output-tokens-stddev 0 \
  --concurrency "$CONCURRENCY" \
  --artifact-dir /artifacts \
  --profile-export-file profile_export.json \
  --extra-inputs "$EXTRA_INPUTS"

if [[ "$MODE" == prefill-* ]]; then
  curl -fsS --max-time 10 "$VLLM_URL/metrics" > "$OUT/metrics-after.txt"
  node "$CACHE_HELPER" verify "$OUT/metrics-before.txt" "$OUT/metrics-after.txt" \
    "$((REQUEST_COUNT + WARMUP_REQUEST_COUNT))" > "$OUT/uncached-prefill.json"
fi
