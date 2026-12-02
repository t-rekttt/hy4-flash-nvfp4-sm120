# Optimized Hy4-flash NVFP4 serving on 2× RTX PRO 6000 Blackwell

Deployment repo for the fastest reproducible vLLM stack for `atakans/Hy4-flash-NVFP4`
on two RTX PRO 6000 Blackwell (SM120) GPUs. No GPU, Docker or model weights are
needed to run the static verification.

## Stack

| Layer | Source | Gain |
|---|---|---|
| Pinned vLLM image `f4c3ca45…` (commit 77766db, Hy4-flash preview) | HTS | baseline |
| SM120 sink-aware sparse MLA + ModelOpt NVFP4 expert loader | HTS overlays | enabler |
| SWA index trim (`HY4_SWA_TRIM=1`) | HTS overlay | prefill +48–53% |
| DFly-5 speculative decode | checkpoint-native | decode ~2.3× |
| `fp8_ds_mla` KV, 34 GiB/GPU, Engram CPU offload | serve flags | 256K context |
| FlashInfer b12x NVFP4 linear auto-preference (PR #67202) | patch | decode step −15.7% at M=1, TTFT −2.8% @8K |
| FlashInfer cute-dsl NVFP4 decode GEMM ≤64 tokens (PR #67633) | patch | TPOT +4–5% at c1/c8 |

The newer merged upstream base (`23b2463…`) additionally contains #68770
(HY4-Flash perf kernels), #67490 (ShardQ sinks), #67659 (iHC sequence
parallelism), #69780 (fused iHC boundary + q/kv-a projection fusion) and
#68365 (fp8_ds_mla KV on SWA layers). Use `Dockerfile.newbase` to build that
variant once the nightly tag is confirmed available. Docker Hub currently
returns no `nightly-23b2463…` tag (queried 2026-12-02); the commit-SHA tag
may exist only on the release registry. The HTS-validated base remains the
default; it has the measured 2× RTX PRO 6000 result.

Two optimizations from the research are deliberately **not** applied:

- SGLang #48262 fused NVFP4 SwiGLU MoE: no vLLM port; vLLM's
  `--moe-backend flashinfer_cutlass` already fuses SwiGLU in its grouped GEMM.
- NVFP4 KV cache: SM12x FlashInfer path rejects attention sinks, which Hy4 Flash
  uses on every layer.

## Layout

```
Dockerfile                 HTS-validated base + patches (primary)
Dockerfile.newbase         newer merged base + #68387 + patches (alternative)
serve.sh                   launch with every performance knob exposed
bench-ab.sh                prefill/decode A/B harness
verify.py                  GPU-free static verifier
vendor/hts/                HTS overlays, tests and GenAI-Perf runner
vendor/prs/                upstream PR diffs (full)
vendor/upstream/           production-code-only patch subsets
```

## Build and run

On the GPU machine with Docker + NVIDIA Container Toolkit:

```bash
hf download atakans/Hy4-flash-NVFP4 \
  --revision 30f201acf0b4f9ba178817bcbc04ccfa3ec473f9 \
  --local-dir ./models/Hy4-flash-NVFP4-atakans
docker build -t hy4-vllm-opt:sm120 .
IMAGE=hy4-vllm-opt:sm120 MODEL_DIR=$PWD/models/Hy4-flash-NVFP4-atakans bash serve.sh
```
The serving configuration uses the model's full **1M-token context**
(`--max-model-len 1048576`, override with `MAX_MODEL_LEN`), 16 GiB KV per GPU,
32 max sequences and 8192 max batched tokens. With `fp8_ds_mla` KV, 16 GiB per
GPU holds roughly 1.5M tokens of cache, so a single 1M-context request fits;
reduce `KV_CACHE_MEMORY_BYTES` if you need more model weight headroom.

## Verification

GPU-free static verifier and CPU regression tests (run anywhere with Python 3):

```bash
py -3.15 verify.py /path/to/vllm/checkout
PYTHONPATH=vendor/hts/patches py -3.15 -m unittest discover -s tests -p 'test_*.py'
```

The verifier checks HTS overlay SHA-256 sums, unified-diff hunk counts, bash
syntax and that every patch target exists in the supplied vLLM checkout.
The unit test covers the vendored SWA index-trim helper. Both local patches
were regenerated against the actual pinned base (77766db) after a clean-clone
check found context drift; that corrected pair was applied and compiled on the
real hardware. `apply_patch.py` was also rewritten to match hunks by content and
fail loudly, rather than silently writing a corrupted file. No Docker build was
run locally (no Docker here): the patched base image was verified by extracting
its rootfs with skopeo/umoci on the Vast host and importing every patched module.

Real-hardware results and the full tuning sweep are in
[BENCHMARK_RESULTS.md](BENCHMARK_RESULTS.md). Tested on 2× RTX PRO 6000 Blackwell
**Server Edition** at 600 W on Vast.ai with the pinned base image extracted and
patched via skopeo/umoci (Docker cannot run inside the Vast container).

The shipped `serve.sh` defaults to the **fastest verified configuration**:
1M context, 16 GiB KV/GPU (~1.69M KV tokens), `fp8_ds_mla` KV, greedy DFly-5,
FlashInfer CUTLASS MoE, SWA index trim, and the two verified compiler fusions
(`enable_qk_norm_rope_fusion`, `fuse_rope_kvcache_cat_mla`). It keeps
`--disable-custom-all-reduce` (crashes on this driver even though P2P works)
and `--disable-flashinfer-autotune` (saves 0 configs after 38 min, so it is
pure startup cost).

| Workload | HTS baseline | Best measured (fused) |
|---|---:|---:|
| Prefill 8K | 6,570 tok/s | 7,450–7,940 tok/s |
| Prefill 32K | 6,899 tok/s | 8,960–10,120 tok/s |
| Decode c1, HTS prompts | 122 tok/s | 96–105 tok/s |
| Decode c8, HTS prompts | 535 tok/s | 439–442 tok/s |
| Longest context | — | 1,040,100 tokens at 5,471 tok/s, no OOM |

Prefill is 13–47% faster than HTS. Decode on this host is 14–21% below HTS;
the residual is not explained by autotune (0 configs) or all-reduce (~1 ms/step),
and is most likely this virtualized host or the per-step sparse-MLA metadata
rebuild. Prefill numbers come from our own client, not GenAI-Perf; decode used
HTS's exact prompt generator. All measurements are in BENCHMARK_RESULTS.md.
