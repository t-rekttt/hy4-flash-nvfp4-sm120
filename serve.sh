#!/usr/bin/env bash
# Launch the optimized Hy4-flash NVFP4 server on 2x RTX PRO 6000 Blackwell.
# All flags that were varied in A/B benchmarks are exposed as env vars.
set -euo pipefail

IMAGE=${IMAGE:-hy4-vllm-opt:sm120}
MODEL_DIR=${MODEL_DIR:?set MODEL_DIR to the NVFP4 checkpoint directory}
PORT=${PORT:-8000}
HOST=${HOST:-127.0.0.1}
VLLM_API_KEY=${VLLM_API_KEY:-EMPTY}

TP=${TP:-2}
DTYPE=${DTYPE:-bfloat16}
MAX_MODEL_LEN=${MAX_MODEL_LEN:-1048576}
MAX_NUM_SEQS=${MAX_NUM_SEQS:-32}
MAX_NUM_BATCHED_TOKENS=${MAX_NUM_BATCHED_TOKENS:-8192}
KV_CACHE_MEMORY_BYTES=${KV_CACHE_MEMORY_BYTES:-16G}
KV_CACHE_DTYPE=${KV_CACHE_DTYPE:-fp8_ds_mla}
GPU_MEMORY_UTILIZATION=${GPU_MEMORY_UTILIZATION:-0.95}
ENGRAM_CONFIG=${ENGRAM_CONFIG:-'{"cpu_offload":true}'}
# Verified on 2x RTX PRO 6000: -7% decode step time, identical outputs.
# Disable with COMPILATION_CONFIG=off (or an empty value).
COMPILATION_CONFIG=${COMPILATION_CONFIG-'{"pass_config":{"enable_qk_norm_rope_fusion":true,"fuse_rope_kvcache_cat_mla":true}}'}

# DFly is checkpoint-native in atakans/Hy4-flash-NVFP4. Passing it explicitly
# makes the greedy spec-decode config independent of checkpoint metadata.
DFLY=${DFLY:-1}
NUM_SPECULATIVE_TOKENS=${NUM_SPECULATIVE_TOKENS:-5}
DRAFT_SAMPLE_METHOD=${DRAFT_SAMPLE_METHOD:-greedy}

# SM120 SWA index trim: measured +48-53% prefill gain.
HY4_SWA_TRIM=${HY4_SWA_TRIM:-1}

# MoE backend is kept at FlashInfer CUTLASS (validated on SM120 with EP=2).
# b12x MoE is available as an experiment via MOE_BACKEND=flashinfer_b12x.
MOE_BACKEND=${MOE_BACKEND:-flashinfer_cutlass}
LINEAR_BACKEND=${LINEAR_BACKEND:-}

# Flags required to reach a healthy 1M-context server on a virtualized host
# (custom all-reduce crashes on this host's driver; FlashInfer autotune saves 0 configs).
DISABLE_FLASHINFER_AUTOTUNE=${DISABLE_FLASHINFER_AUTOTUNE:-1}
DISABLE_CUSTOM_ALL_REDUCE=${DISABLE_CUSTOM_ALL_REDUCE:-1}
EXTRA_ARGS=${EXTRA_ARGS:-}

# Compiler-fusion config is set above (COMPILATION_CONFIG).

SPEC_ARGS=()
if [[ $DFLY == 1 ]]; then
  SPEC_ARGS=(--speculative-config "{\"method\":\"dfly\",\"num_speculative_tokens\":${NUM_SPECULATIVE_TOKENS},\"draft_sample_method\":\"${DRAFT_SAMPLE_METHOD}\"}")
fi
LINEAR_ARGS=()
if [[ -n $LINEAR_BACKEND ]]; then
  LINEAR_ARGS=(--linear-backend "$LINEAR_BACKEND")
fi
STABILITY_ARGS=()
if [[ $DISABLE_FLASHINFER_AUTOTUNE == 1 ]]; then STABILITY_ARGS+=(--disable-flashinfer-autotune); fi
if [[ $DISABLE_CUSTOM_ALL_REDUCE == 1 ]]; then STABILITY_ARGS+=(--disable-custom-all-reduce); fi
COMPILE_ARGS=()
if [[ -n $COMPILATION_CONFIG && $COMPILATION_CONFIG != off ]]; then COMPILE_ARGS=(--compilation-config "$COMPILATION_CONFIG"); fi

exec docker run --rm --gpus all --ipc=host \
  --publish "${HOST}:${PORT}:8000" \
  --env VLLM_API_KEY \
  --env "HY4_SWA_TRIM=${HY4_SWA_TRIM}" \
  --env "CUTE_DSL_ARCH=sm_120a" \
  --env "VLLM_WORKER_MULTIPROC_METHOD=spawn" \
  --env "PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF}" \
  --volume "$MODEL_DIR:/model:ro" \
  "$IMAGE" /model \
  --served-model-name hy4-flash \
  --host 0.0.0.0 --port 8000 \
  --tensor-parallel-size "$TP" \
  --dtype "$DTYPE" \
  --max-model-len "$MAX_MODEL_LEN" --scheduler-reserve-full-isl \
  --max-num-seqs "$MAX_NUM_SEQS" \
  --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS" \
  --kv-cache-memory-bytes "$KV_CACHE_MEMORY_BYTES" \
  --kv-cache-dtype "$KV_CACHE_DTYPE" \
  --gpu-memory-utilization "$GPU_MEMORY_UTILIZATION" \
  --moe-backend "$MOE_BACKEND" \
  --engram-config "$ENGRAM_CONFIG" \
  "${SPEC_ARGS[@]}" \
  "${LINEAR_ARGS[@]}" \
  "${STABILITY_ARGS[@]}" \
  "${COMPILE_ARGS[@]}" \
  ${EXTRA_ARGS}
