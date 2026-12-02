# SPDX-License-Identifier: Apache-2.0
ARG VLLM_BASE_IMAGE=vllm/vllm-openai@sha256:f4c3ca45840d5612d673b9723f8a82740707a2e5ff06c02df03246f4276a7c69
ARG VLLM_ROOT=/usr/local/lib/python3.12/dist-packages/vllm

# Keep source overlays and tests out of the customer runtime image.
FROM ${VLLM_BASE_IMAGE} AS patch-build

ARG VLLM_BASE_IMAGE
ARG VLLM_ROOT
WORKDIR /tmp/hts-hy4-build

COPY patches/SHA256SUMS \
     patches/attention.py \
     patches/dfly_config.py \
     patches/hy_v4_attention.py \
     patches/mla_attention.py \
     patches/model.py \
     patches/sm120.py \
     patches/swa_index_trim.py \
     ./patches/

# Verify the reviewed patch set and fail if the pinned base has moved its targets.
RUN set -eu; \
    test "$VLLM_BASE_IMAGE" = "vllm/vllm-openai@sha256:f4c3ca45840d5612d673b9723f8a82740707a2e5ff06c02df03246f4276a7c69" || { echo "VLLM_BASE_IMAGE override is not the reviewed digest"; exit 1; }; \
    sha256sum -c patches/SHA256SUMS; \
    for path in \
      models/hy_v4_flash/nvidia/attention.py \
      models/hy_v4_flash/nvidia/model.py \
      models/hy_v4/nvidia/attention.py \
      models/hy_v4/dfly_config.py \
      model_executor/layers/attention/mla_attention.py; do \
      test -f "$VLLM_ROOT/$path" || { echo "missing $VLLM_ROOT/$path"; exit 1; }; \
    done; \
    install -m 0644 patches/attention.py "$VLLM_ROOT/models/hy_v4_flash/nvidia/attention.py"; \
    install -m 0644 patches/model.py "$VLLM_ROOT/models/hy_v4_flash/nvidia/model.py"; \
    install -m 0644 patches/sm120.py "$VLLM_ROOT/models/hy_v4_flash/nvidia/sm120.py"; \
    install -m 0644 patches/swa_index_trim.py "$VLLM_ROOT/models/hy_v4_flash/nvidia/swa_index_trim.py"; \
    install -m 0644 patches/hy_v4_attention.py "$VLLM_ROOT/models/hy_v4/nvidia/attention.py"; \
    install -m 0644 patches/dfly_config.py "$VLLM_ROOT/models/hy_v4/dfly_config.py"; \
    install -m 0644 patches/mla_attention.py "$VLLM_ROOT/model_executor/layers/attention/mla_attention.py"; \
    python3 -m py_compile \
      "$VLLM_ROOT/models/hy_v4_flash/nvidia/attention.py" \
      "$VLLM_ROOT/models/hy_v4_flash/nvidia/model.py" \
      "$VLLM_ROOT/models/hy_v4_flash/nvidia/sm120.py" \
      "$VLLM_ROOT/models/hy_v4_flash/nvidia/swa_index_trim.py" \
      "$VLLM_ROOT/models/hy_v4/nvidia/attention.py" \
      "$VLLM_ROOT/models/hy_v4/dfly_config.py" \
      "$VLLM_ROOT/model_executor/layers/attention/mla_attention.py"

# Import patched modules against the pinned vLLM APIs without initializing a model.
RUN python3 -c 'import importlib; modules=("vllm.models.hy_v4_flash.nvidia.attention", "vllm.models.hy_v4_flash.nvidia.model", "vllm.models.hy_v4_flash.nvidia.sm120", "vllm.models.hy_v4_flash.nvidia.swa_index_trim", "vllm.models.hy_v4.nvidia.attention", "vllm.models.hy_v4.dfly_config", "vllm.model_executor.layers.attention.mla_attention"); [importlib.import_module(module) for module in modules]'

COPY tests/test_swa_index_trim.py tests/test_swa_prefill.py /opt/hts-hy4-tests/
COPY patches/swa_index_trim.py /opt/hts-hy4-tests/swa_index_trim.py
COPY benchmarks/swa_prefill.py /opt/hts-hy4-tests/benchmarks/swa_prefill.py

# Run CPU-only regression tests during image construction, before publishing layers.
RUN PYTHONPATH=/opt/hts-hy4-tests python3 -m unittest discover \
      -s /opt/hts-hy4-tests -p 'test_*.py' -v

FROM ${VLLM_BASE_IMAGE} AS runtime

ARG VLLM_ROOT
COPY --from=patch-build ${VLLM_ROOT}/models/hy_v4_flash/nvidia/attention.py ${VLLM_ROOT}/models/hy_v4_flash/nvidia/attention.py
COPY --from=patch-build ${VLLM_ROOT}/models/hy_v4_flash/nvidia/model.py ${VLLM_ROOT}/models/hy_v4_flash/nvidia/model.py
COPY --from=patch-build ${VLLM_ROOT}/models/hy_v4_flash/nvidia/sm120.py ${VLLM_ROOT}/models/hy_v4_flash/nvidia/sm120.py
COPY --from=patch-build ${VLLM_ROOT}/models/hy_v4_flash/nvidia/swa_index_trim.py ${VLLM_ROOT}/models/hy_v4_flash/nvidia/swa_index_trim.py
COPY --from=patch-build ${VLLM_ROOT}/models/hy_v4/nvidia/attention.py ${VLLM_ROOT}/models/hy_v4/nvidia/attention.py
COPY --from=patch-build ${VLLM_ROOT}/models/hy_v4/dfly_config.py ${VLLM_ROOT}/models/hy_v4/dfly_config.py
COPY --from=patch-build ${VLLM_ROOT}/model_executor/layers/attention/mla_attention.py ${VLLM_ROOT}/model_executor/layers/attention/mla_attention.py

ENV CUTE_DSL_ARCH=sm_120a \
    VLLM_WORKER_MULTIPROC_METHOD=spawn \
    HOME=/home/hts \
    HF_HOME=/home/hts/.cache/huggingface \
    TRITON_CACHE_DIR=/home/hts/.triton \
    TORCHINDUCTOR_CACHE_DIR=/home/hts/.cache/torch-inductor

LABEL org.opencontainers.image.title="HTS vLLM Hy4 Flash SM120 SWA trim" \
      org.opencontainers.image.source="https://huggingface.co/high-tech-system/Hy4-flash-NVFP4-vLLM-SM120" \
      org.opencontainers.image.licenses="Apache-2.0 AND MIT"

# Run the inference service without root privileges. Give compiled and model caches
# an owned home directory outside world-writable /tmp.
RUN groupadd --gid 10001 hts \
    && useradd --uid 10001 --gid 10001 --home-dir /home/hts --no-create-home --shell /usr/sbin/nologin hts \
    && install -d -o 10001 -g 10001 -m 0750 \
      /home/hts \
      /home/hts/.cache/flashinfer \
      /home/hts/.cache/huggingface \
      /home/hts/.cache/torch/kernels \
      /home/hts/.cache/vllm \
      /home/hts/.cache/torch-inductor \
      /home/hts/.triton
USER 10001:10001
COPY --chown=10001:10001 docker-entrypoint.sh /usr/local/bin/hts-vllm-entrypoint
RUN chmod 0555 /usr/local/bin/hts-vllm-entrypoint
ENTRYPOINT ["/usr/local/bin/hts-vllm-entrypoint"]
