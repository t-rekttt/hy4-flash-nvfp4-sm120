# SPDX-License-Identifier: Apache-2.0
# Optimized Hy4-flash NVFP4 serving image for 2x RTX PRO 6000 Blackwell (SM120).
# HTS-validated base (77766db) + SM120 overlays + open NVFP4 kernel wins.
# For the newer all-merged base (23b2463), see Dockerfile.newbase.
ARG VLLM_BASE_IMAGE=vllm/vllm-openai@sha256:f4c3ca45840d5612d673b9723f8a82740707a2e5ff06c02df03246f4276a7c69
ARG VLLM_ROOT=/usr/local/lib/python3.12/dist-packages/vllm

FROM ${VLLM_BASE_IMAGE} AS patch-build
ARG VLLM_BASE_IMAGE
ARG VLLM_ROOT
WORKDIR /tmp/hy4-opt-build

COPY apply_patch.py ./apply_patch.py
COPY patches/0001-sm120-patched-linear-kernels.patch ./patches/
COPY patches/0002-sm12x-cutedsl-nvfp4-decode.patch ./patches/
COPY vendor/hts/patches/SHA256SUMS ./vendor/hts/patches/
COPY vendor/hts/patches/attention.py \
     vendor/hts/patches/dfly_config.py \
     vendor/hts/patches/hy_v4_attention.py \
     vendor/hts/patches/mla_attention.py \
     vendor/hts/patches/model.py \
     vendor/hts/patches/sm120.py \
     vendor/hts/patches/swa_index_trim.py \
     ./vendor/hts/patches/

RUN set -eu; \
    test "$VLLM_BASE_IMAGE" = "vllm/vllm-openai@sha256:f4c3ca45840d5612d673b9723f8a82740707a2e5ff06c02df03246f4276a7c69" \
      || { echo "VLLM_BASE_IMAGE override is not the reviewed digest"; exit 1; }; \
    cd vendor/hts && sha256sum -c patches/SHA256SUMS && cd ..; \
    for path in \
      models/hy_v4_flash/nvidia/attention.py \
      models/hy_v4_flash/nvidia/model.py \
      models/hy_v4/nvidia/attention.py \
      models/hy_v4/dfly_config.py \
      model_executor/layers/attention/mla_attention.py \
      model_executor/kernels/linear/__init__.py \
      model_executor/kernels/linear/nvfp4/flashinfer.py \
      utils/flashinfer.py; do \
      test -f "$VLLM_ROOT/$path" || { echo "missing $VLLM_ROOT/$path"; exit 1; }; \
    done; \
    install -m 0644 vendor/hts/patches/attention.py "$VLLM_ROOT/models/hy_v4_flash/nvidia/attention.py"; \
    install -m 0644 vendor/hts/patches/model.py "$VLLM_ROOT/models/hy_v4_flash/nvidia/model.py"; \
    install -m 0644 vendor/hts/patches/sm120.py "$VLLM_ROOT/models/hy_v4_flash/nvidia/sm120.py"; \
    install -m 0644 vendor/hts/patches/swa_index_trim.py "$VLLM_ROOT/models/hy_v4_flash/nvidia/swa_index_trim.py"; \
    install -m 0644 vendor/hts/patches/hy_v4_attention.py "$VLLM_ROOT/models/hy_v4/nvidia/attention.py"; \
    install -m 0644 vendor/hts/patches/dfly_config.py "$VLLM_ROOT/models/hy_v4/dfly_config.py"; \
    install -m 0644 vendor/hts/patches/mla_attention.py "$VLLM_ROOT/model_executor/layers/attention/mla_attention.py"; \
    python3 apply_patch.py patches/0001-sm120-patched-linear-kernels.patch /usr/local/lib/python3.12/dist-packages 1; \
    python3 apply_patch.py patches/0002-sm12x-cutedsl-nvfp4-decode.patch /usr/local/lib/python3.12/dist-packages 1; \
    python3 -m py_compile \
      "$VLLM_ROOT/models/hy_v4_flash/nvidia/attention.py" \
      "$VLLM_ROOT/models/hy_v4_flash/nvidia/model.py" \
      "$VLLM_ROOT/models/hy_v4_flash/nvidia/sm120.py" \
      "$VLLM_ROOT/models/hy_v4_flash/nvidia/swa_index_trim.py" \
      "$VLLM_ROOT/models/hy_v4/nvidia/attention.py" \
      "$VLLM_ROOT/models/hy_v4/dfly_config.py" \
      "$VLLM_ROOT/model_executor/layers/attention/mla_attention.py" \
      "$VLLM_ROOT/model_executor/kernels/linear/__init__.py" \
      "$VLLM_ROOT/model_executor/kernels/linear/nvfp4/flashinfer.py" \
      "$VLLM_ROOT/utils/flashinfer.py"

RUN python3 -c 'import importlib; modules=("vllm.models.hy_v4_flash.nvidia.attention", "vllm.models.hy_v4_flash.nvidia.model", "vllm.models.hy_v4_flash.nvidia.sm120", "vllm.models.hy_v4_flash.nvidia.swa_index_trim", "vllm.models.hy_v4.nvidia.attention", "vllm.models.hy_v4.dfly_config", "vllm.model_executor.layers.attention.mla_attention", "vllm.model_executor.kernels.linear", "vllm.model_executor.kernels.linear.nvfp4.flashinfer", "vllm.utils.flashinfer"); [importlib.import_module(module) for module in modules]'

FROM ${VLLM_BASE_IMAGE} AS runtime
ARG VLLM_ROOT
COPY --from=patch-build ${VLLM_ROOT}/models/hy_v4_flash/nvidia/attention.py ${VLLM_ROOT}/models/hy_v4_flash/nvidia/attention.py
COPY --from=patch-build ${VLLM_ROOT}/models/hy_v4_flash/nvidia/model.py ${VLLM_ROOT}/models/hy_v4_flash/nvidia/model.py
COPY --from=patch-build ${VLLM_ROOT}/models/hy_v4_flash/nvidia/sm120.py ${VLLM_ROOT}/models/hy_v4_flash/nvidia/sm120.py
COPY --from=patch-build ${VLLM_ROOT}/models/hy_v4_flash/nvidia/swa_index_trim.py ${VLLM_ROOT}/models/hy_v4_flash/nvidia/swa_index_trim.py
COPY --from=patch-build ${VLLM_ROOT}/models/hy_v4/nvidia/attention.py ${VLLM_ROOT}/models/hy_v4/nvidia/attention.py
COPY --from=patch-build ${VLLM_ROOT}/models/hy_v4/dfly_config.py ${VLLM_ROOT}/models/hy_v4/dfly_config.py
COPY --from=patch-build ${VLLM_ROOT}/model_executor/layers/attention/mla_attention.py ${VLLM_ROOT}/model_executor/layers/attention/mla_attention.py
COPY --from=patch-build ${VLLM_ROOT}/model_executor/kernels/linear/__init__.py ${VLLM_ROOT}/model_executor/kernels/linear/__init__.py
COPY --from=patch-build ${VLLM_ROOT}/model_executor/kernels/linear/nvfp4/flashinfer.py ${VLLM_ROOT}/model_executor/kernels/linear/nvfp4/flashinfer.py
COPY --from=patch-build ${VLLM_ROOT}/utils/flashinfer.py ${VLLM_ROOT}/utils/flashinfer.py
ENV CUTE_DSL_ARCH=sm_120a \
    VLLM_WORKER_MULTIPROC_METHOD=spawn \
    HOME=/home/hts \
    HF_HOME=/home/hts/.cache/huggingface \
    TRITON_CACHE_DIR=/home/hts/.triton \
    TORCHINDUCTOR_CACHE_DIR=/home/hts/.cache/torch-inductor
RUN groupadd --gid 10001 hts \
    && useradd --uid 10001 --gid 10001 --home-dir /home/hts --no-create-home --shell /usr/sbin/nologin hts \
    && install -d -o 10001 -g 10001 -m 0750 \
      /home/hts /home/hts/.cache/flashinfer /home/hts/.cache/huggingface \
      /home/hts/.cache/torch/kernels /home/hts/.cache/vllm \
      /home/hts/.cache/torch-inductor /home/hts/.triton
USER 10001:10001
COPY --chown=10001:10001 docker-entrypoint.sh /usr/local/bin/hy4-vllm-entrypoint
RUN chmod 0555 /usr/local/bin/hy4-vllm-entrypoint
ENTRYPOINT ["/usr/local/bin/hy4-vllm-entrypoint"]
