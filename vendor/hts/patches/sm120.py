# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hy4-flash sparse and sliding MLA through FlashInfer's SM120 kernels.

Capability 12 (RTX 50, RTX PRO Blackwell, DGX Spark) has no FlashMLA. FlashInfer's
SM120 sparse MLA decode kernel has the same layout Hy4-flash uses (latent 512 +
rotary 64, packed fp8_ds_mla rows, top-k 512 and 2048) and takes a per-head sink;
the shared `FLASHINFER_MLA_SPARSE_SM120` impl does not forward one.
"""

import os

import torch

_TRIM_SWA = os.environ.get("HY4_SWA_TRIM", "1") != "0"

from vllm.v1.attention.backends.mla.flashinfer_mla_sparse import (
    FlashInferMLASparseSM120Backend,
    _get_workspace_buffer,
)
from vllm.v1.attention.backends.mla.flashinfer_mla_sparse_sm120 import (
    FlashInferMLASparseSM120Impl,
)
from vllm.models.hy_v4_flash.nvidia.swa_index_trim import (
    configured_swa_index_width,
    trim_swa_indices,
)


class FlashSM120Impl(FlashInferMLASparseSM120Impl):
    """SM120 impl that hands Hy4's per-head learnable sink to the kernel."""

    def __init__(
        self,
        num_heads,
        head_size,
        scale,
        num_kv_heads,
        alibi_slopes,
        sliding_window,
        *args,
        **mla_args,
    ) -> None:
        sinks = mla_args.pop("sinks", None)
        # The causal window comes from FlashWindowIndexer's indices, not the kernel.
        super().__init__(
            num_heads, head_size, scale, num_kv_heads, alibi_slopes, None,
            *args, **mla_args,
        )  # fmt: skip
        if sinks is not None and (
            sinks.dtype != torch.float32 or tuple(sinks.shape) != (num_heads,)
        ):
            raise ValueError(
                f"Flash SM120 sinks must be float32 ({num_heads},), got "
                f"{sinks.dtype} {tuple(sinks.shape)}"
            )
        self.sinks = sinks
        # Sliding-window layers can share a wider index buffer with sparse-attention layers.
        # The window indexer writes valid entries into [0, sliding_window) and masks the rest.
        # Passing masked columns to the sparse kernel wastes work; trim to the active window.
        self.index_width = configured_swa_index_width(sliding_window, _TRIM_SWA)
        if self.index_width is not None:
            from vllm.logger import init_logger

            init_logger(__name__).info_once(
                "Flash SM120 SWA: trimming the index list to the %d-token window",
                self.index_width,
            )

    def _run_mqa_kernel(self, q, kv_cache, topk_indices_physical):
        topk_indices_physical = trim_swa_indices(
            topk_indices_physical, self.index_width
        )
        output = q.new_empty((q.shape[0], self.num_heads, self.kv_lora_rank))
        if self._workspace_buffer is None:
            self._workspace_buffer = _get_workspace_buffer(q.device)

        from vllm.utils.flashinfer import (
            flashinfer_trtllm_batch_decode_with_kv_cache_mla,
        )

        capacity = topk_indices_physical.shape[1]
        out = flashinfer_trtllm_batch_decode_with_kv_cache_mla(
            query=q.unsqueeze(1),
            kv_cache=kv_cache.view(torch.uint8).unsqueeze(1),
            workspace_buffer=self._workspace_buffer,
            qk_nope_head_dim=self.qk_nope_head_dim,
            kv_lora_rank=self.kv_lora_rank,
            qk_rope_head_dim=self.qk_rope_head_dim,
            block_tables=topk_indices_physical.unsqueeze(1),
            seq_lens=None,
            max_seq_len=capacity,
            out=output.unsqueeze(1),
            bmm1_scale=self.scale,
            bmm2_scale=1.0,
            sparse_mla_top_k=capacity,
            kv_scale_format=self.kv_scale_format,
            sinks=None if self.sinks is None else [self.sinks],
        )
        return out.squeeze(1)


class FlashSM120SparseBackend(FlashInferMLASparseSM120Backend):
    @staticmethod
    def get_impl_cls():
        return FlashSM120Impl

    @classmethod
    def supports_sink(cls) -> bool:
        return True

    @classmethod
    def supports_pcp(cls) -> bool:
        return False

    @classmethod
    def supports_dcp(cls) -> bool:
        return False


class FlashSM120SWABackend(FlashSM120SparseBackend):
    @classmethod
    def supports_sliding_window(cls) -> bool:
        return True
