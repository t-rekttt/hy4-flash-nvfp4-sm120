# Hy4-flash NVFP4 on 2x RTX PRO 6000 Blackwell — benchmark results

Run date: 2026-12-01/02 (UTC), Vast.ai instance 63577617.

## Tuned result (2026-12-02): the config now running

After a sweep of 24 server configs (see "Speed tuning"), the fastest config adds
two compiler fusion passes to the launch:
`--compilation-config '{"pass_config":{"enable_qk_norm_rope_fusion":true,"fuse_rope_kvcache_cat_mla":true}}'`.
Everything else is unchanged: 1M context, 16 GiB KV, DFly-5, CUTLASS MoE. Same suite as the first run, same
prompts and seeds, same client:

| Workload | First run | **Tuned** | Change | HTS baseline |
|---|---|---|---|---|
| Prefill 8K | 6,791 | **7,942 tok/s** | +17% | 6,570 |
| Prefill 32K | 9,326 | **10,121 tok/s** | +9% | 6,899 |
| Decode c1 (per request) | 99.1 | **135.2 tok/s** | +36% | 122 |
| Decode c8 total | 428.8 | **465.3 tok/s** | +9% | 535 |
| Decode c16 total | 730.0 | 638.6 tok/s | −13%* | — |
| 262K prompt prefill (8 streams decoding) | 4,207 | **7,821 tok/s** | +86% | — |
| …the 8 decode streams meanwhile | 31.4 /stream | **47.0 /stream** | +50% | — |
| ~1M prompt (1,040,100 tok) prefill | 4,515 (230 s) | **5,471 tok/s (190 s)** | +21% | — |

*How much of this the fusion explains:* the random-word suite above swings with how
many DFly drafts get accepted, so for the effect of the change alone, use the fixed real-task probe
(same 8 prompts every run, 600 tokens out, greedy):

| Fixed real-task probe | No fusion (median of 4 runs) | Fused (median of 3 runs) | Change |
|---|---|---|---|
| Decode c1 per request | 84.2 tok/s | 86.6–88.0 tok/s | +3–4% |
| Decode c1 step time | 36.1 ms | 33.4–34.0 ms | −7% |
| Decode c8 total | 282 tok/s | 295–306 tok/s | +5–8% |
| Decode c16 total, same prompts, back to back | 452 tok/s | 471–488 tok/s | +4–8% |
| Prefill 8K / 32K | 7,528 / 8,868 | 7,450–7,712 / 8,961–8,994 | ±2% (noise) |

\*Run-to-run noise on the random-word suite is large. Rerunning the same suite **without** the fusion
today gave c1 110.7, c8 485.9, c16 778.4 tok/s, versus 99.1 / 428.8 / 730.0 yesterday with the same flags. So
the random-word c16 drop (778 → 639) can't be read as a regression. On the fixed
real-task prompts, c16 went **up** 4–8% with the fusion (A/B above). The +36% at c1 and +86% for the 262K
prompt are partly the same kind of variance in the earlier run. Take the fixed-probe numbers as the
fusion's real effect: **about 7% less time per decode step, +4–8% decode throughput, prefill unchanged**.

**Output check:** greedy answers to 12 Q&A prompts and 4 needle-in-a-haystack retrievals at 20K, 200K (depth 10% and 90%)
and 604K tokens are **identical** with and without the fusion. Both score 12/12 and 4/4.

Tuned server: no OOM, no `ERROR`, no tracebacks. KV 1,690,212 tokens, unchanged.

---

The rest of this file is the first run (2026-12-01), which used the server without the fusion.

## Hardware

| Item | Value |
|---|---|
| GPUs | 2x NVIDIA RTX PRO 6000 Blackwell **Server Edition**, 97,887 MiB each, SM 12.0 |
| Power limit | **600 W** per GPU (default = max = 600 W; not capped) |
| Max SM clock | 2,430 MHz |
| Driver | 580.196.07 |
| Interconnect | PCIe Gen5 x16, topology `NODE` (no NVLink), same NUMA node |
| Host | Ubuntu 22.04 container, 755 GiB RAM shown, 500 GB disk |
| Peak use in tests | 75.9 GiB/GPU, 469 W, 63 °C |

## Build route

Docker can't be used on this host. The Vast instance is itself an unprivileged
container, and every Docker path failed with `unshare: operation not permitted`:
BuildKit (bind mount), the legacy builder, and `docker run` with both the
overlayfs and vfs storage drivers. dockerd also needed `--iptables=false --bridge=none`.

What runs instead is **the pinned base image itself, without Docker around it**:

1. `skopeo copy` of `vllm/vllm-openai@sha256:f4c3ca45…` (commit 77766db,
   `inferactinc/hy4-oss:hy4-flash-x86_64-cu130-77766db`) into an OCI layout,
   then `umoci unpack --rootless` (25 GB rootfs).
2. The Dockerfile's patch stage on that rootfs: SHA256SUMS check, the 7 HTS overlay
   files installed, both patches applied with `apply_patch.py`, `py_compile` and the
   Dockerfile's import check. All passed.
3. The image's packages (torch 2.14.0+cu130, vLLM 0.1.dev25463+g77766db1f,
   FlashInfer 0.7.4) run under a standalone CPython 3.12.16 (uv). Its `.pth`
   points at the image's `dist-packages`, `CUDA_HOME` points at the image's CUDA 13.0, and the host's
   driver libraries are used. None of the image's `.so` files need glibc newer than the host's 2.35.
   A chroot isn't possible either (`mount proc` is denied).

Launcher: `/workspace/hy4/serve-direct.sh`, the direct equivalent of `serve.sh` plus
`docker-entrypoint.sh`.

## Engine flags (as running)

```
vllm serve /workspace/hy4/models/Hy4-flash-NVFP4-atakans   # rev 30f201ac
  --reasoning-parser hy_v4 --enable-auto-tool-choice --tool-call-parser hy_v4
  --served-model-name hy4-flash --tensor-parallel-size 2 --dtype bfloat16
  --max-model-len 1048576 --scheduler-reserve-full-isl
  --max-num-seqs 32 --max-num-batched-tokens 8192
  --kv-cache-memory-bytes 16G --gpu-memory-utilization 0.95
  --kv-cache-dtype fp8_ds_mla --moe-backend flashinfer_cutlass
  --engram-config '{"cpu_offload":true}'
  --speculative-config '{"method":"dfly","num_speculative_tokens":5,"draft_sample_method":"greedy"}'
  --disable-flashinfer-autotune --disable-custom-all-reduce
env: HY4_SWA_TRIM=1 CUTE_DSL_ARCH=sm_120a VLLM_WORKER_MULTIPROC_METHOD=spawn
     PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
```

Backends the log confirms: `FlashInferCuteDslNvFp4LinearKernel` (NVFP4 GEMM),
`FLASHINFER_CUTLASS` (MoE), `FLASHINFER_MLA_SPARSE_SM120` (attention, sinks →
sparse MQA prefill), "Flash SM120 SWA: trimming the index list to the 512-token
window", `fp8_ds_mla` KV, DFly-5 greedy, all-reduce `PYNCCL` only. The SM120 order
from patch 0001 is CuteDsl → **B12x → Cutlass** (B12x moved ahead of Cutlass).

## Method

GenAI-Perf (`bench-ab.sh`) needs Docker, so I used an aiohttp client
(`hy4bench.py`) with the same settings as HTS: `/v1/chat/completions`, streaming,
`temperature 0`, `ignore_eos`, `reasoning_effort: no_think`, the same ISL/OSL. Each
prompt is a unique random-word text with a salted prefix. Lengths are measured with
`/tokenize`, and token counts come from the server's `usage` block. Prefix-cache hit
rate stayed at 0–7%, which is the chat-template header only, so prefill is uncached.
Prefill tok/s = prompt tokens / TTFT for each request. Decode tok/s per request =
(output − 1) / (time from first token to the end).

## Results: speed (1M-capable server, 16 GiB KV)

| Workload | This run | HTS published baseline | Δ |
|---|---|---|---|
| Prefill 8K, c1 (6 req, 8,205 tok) | **6,791 tok/s** (TTFT 1.25 s) | 6,570 | +3.4% |
| Prefill 32K, c1 (4 req, 32,843 tok) | **9,326 tok/s** (TTFT 3.57 s) | 6,899 | +35% |
| Decode 512/1000, c1 | **99.1 tok/s** (TPOT 10.6 ms) | 122 | −19% |
| Decode 512/1000, c8 aggregate | **428.8 tok/s** (67.7/stream, TPOT 15.5 ms) | 535 | −20% |
| Decode 512/1000, c16 aggregate | **730.0 tok/s** (53.3/stream, TPOT 19.2 ms) | — | — |

How to read these:
- Prefill matches or beats the baseline. The 32K gain is larger than the README
  expected (7,000–8,500). That may come from the SWA trim plus this client
  measuring TTFT directly rather than through GenAI-Perf's proxy, so it should be
  checked with GenAI-Perf before it's quoted.
- Decode is about 20% under the HTS figure. The likely causes are
  **`--disable-custom-all-reduce`**, which sends every TP all-reduce through NCCL over
  PCIe (decode is all-reduce-bound at small batch), and **`--disable-flashinfer-autotune`**,
  which ran with no tuned MoE tactics (no autotune cache file was ever written). Random-word prompts may also
  lower DFly acceptance compared with GenAI-Perf's synthetic corpus. None of these
  have been isolated yet.

## 1M context

| Item | Value |
|---|---|
| Configured `--max-model-len` | **1,048,576** |
| KV budget | `--kv-cache-memory-bytes 16G` per GPU, `fp8_ds_mla` |
| Reported KV capacity | **1,690,212 tokens**, "Maximum concurrency for 1,048,576 tokens per request: 1.61x" |
| KV cost | 16 GiB / 1,690,212 ≈ **10.2 KB/token/GPU**. The earlier 34 GiB run gave 3,277,817 tokens ≈ 10.9 KB |
| GPU memory in use | 75.9 GiB / 95.0 GiB per GPU, flat through every test |
| 1M prompt tested? | **Yes, 1,040,100 prompt tokens** |

| Long-context test | Result |
|---|---|
| **~1M prompt** (1,040,100 tok, 32 out) + 1 decode stream | Prefill **4,515 tok/s**, TTFT **230.4 s**, completed. Decode after the prompt 83 tok/s. KV usage peaked at about 62% of capacity. The decode stream that ran alongside was starved during the prefill (3.5 tok/s average over the window) but finished. Server stayed healthy |
| **262K prompt** (262,148 tok, 64 out) + 8 concurrent decode streams (512 in/3,000 out) | Prefill **4,207 tok/s**, TTFT 62.3 s. The 8 streams kept going: **31.4 tok/s/stream average (min 29.4), 233 tok/s aggregate**, 24,000 tokens, 0 errors |

## Stability

- 16 concurrent decode streams (32 requests × 1,000 tokens): 0 errors, 730 tok/s aggregate.
- 8 decode streams plus the 262K prefill, then the 1M prefill: 0 errors, `/health` 200 after each step.
- Server log at the end: 0 `out of memory`, 0 `ERROR`, 0 tracebacks. Peak 469 W, 63 °C.

## Errors found and fixed

1. **Docker unusable on Vast** → switched to the skopeo/umoci rootfs plus a direct launch (see Build route).
2. **Patch 0001 doesn't apply to 77766db.** Hunk 1 expected `init_nvfp4_linear_kernel(use_a16, act_dtype)`
   at line 1309, but this base has `init_nvfp4_linear_kernel(use_a16: bool = False)` at line 1302,
   with no `act_dtype`. I regenerated the patch against the base, with the same `_prioritize_b12x_nvfp4` code.
3. **Patch 0002 hunk 3** (`utils/flashinfer.py`) depended on a function this base doesn't have
   (`has_flashinfer_cutedsl_moe_bf16`) and only applied under GNU patch with fuzz 2. I regenerated it
   with this base's real surrounding lines. The insertion point is the same.
4. **`apply_patch.py` corrupted files without reporting it.** It trusted the hunk line numbers, never checked
   the surrounding lines, and wrote the file once per hunk from a stale buffer. With the old 0001 that
   would have produced a broken `__init__.py`. I rewrote `apply_one` to find each hunk by matching its
   surrounding and removed lines, taking the match nearest the stated line, and to stop with an error
   when a hunk matches nowhere. Its output now matches GNU `patch -p1` exactly on both patches.
5. **CUDA OOM during CUDA graph capture** at `--max-model-len 262144 --kv-cache-memory-bytes 34G`:
   "Tried to allocate 806.00 MiB … 639.69 MiB free … 94.27 GiB in use". 95 GiB − ~52 GiB weights − 34 GiB KV
   leaves about 8.5 GiB for activations and graph capture, which isn't enough. **Fix:** 16 GiB KV, which
   still holds 1.69M tokens, plus `expandable_segments:True`.
6. **FlashInfer autotune never finished**: it restarted repeated passes over `trtllm::fused_moe::gemm1/2`
   and wrote no cache file. **Workaround:** `--disable-flashinfer-autotune`, at some likely cost to decode
   and MoE speed.
7. **Custom all-reduce crashed during graph capture**: `custom_all_reduce.cuh:166 'invalid argument'`,
   "Worker proc VllmWorker-0 died", because GPU peer-to-peer access isn't available on this
   virtualized host. **Fix:** `--disable-custom-all-reduce`.

Fixes 2–4 are in `/workspace/hy4` on the remote. Copies are in `.tmp/remote-fixes/` locally and not
committed. Fixes 5–7 are flags in `serve-direct.sh`.

## HTS-corpus decode and FlashInfer autotune (2026-12-02)

Decode was rerun with **GenAI-Perf 0.0.9's own synthetic prompts**, the version in the
`tritonserver:24.12-py3-sdk` image HTS used. Same generator code, same bundled `sonnets.txt` corpus,
same seed (20261121), same settings as `run_genai_perf.sh decode`: 512 in / 1,000 out, streaming chat,
temperature 0, `ignore_eos`, `no_think`, request count max(6, 2×c), no warmup. The client is a Python
port of that generator (`.tmp/remote-fixes/gp/gp_decode.py`), not the GenAI-Perf binary, which needs Docker.
"Output throughput" is GenAI-Perf's definition: total output tokens ÷ benchmark span.

Tuned server (fusion on), each config run twice:

| | Autotune off | Autotune on | HTS baseline |
|---|---|---|---|
| c1 output throughput | 96.0 / 105.0 tok/s | 95.2 / 104.9 tok/s | 122 |
| c1 per-request decode | 99.1 / 106.9 tok/s | 98.4 / 107.0 tok/s | — |
| c1 step time | 33.79 / 33.35 ms | 34.08 / 33.37 ms | — |
| c8 output throughput | 442.1 / 439.3 tok/s | 443.6 / 440.0 tok/s | 535 |
| c8 step time | 61.92 / 58.51 ms | 61.71 / 58.42 ms | — |
| DFly accept length (of 6) | 3.25–3.50 | 3.21–3.50 | — |
| Server startup | 75 s | 2,447 s (41 min) | — |

**Autotune makes no difference.** Every pair is within 1%, and step time is identical to 0.3 ms.
The reason is in the log: tuning ran 38 min (168 `fp4_gemm`, 2,277 MoE gemm1 and 2,465 MoE gemm2 profiles),
then reported `Saved 0 configs`. The cache file is just metadata, 1,065 bytes, and a second autotune
start re-tunes from scratch. For SM120 with the CUTLASS MoE path, FlashInfer's default tactics already
win, so the tuner records no override. Keep `--disable-flashinfer-autotune`: it changes nothing except
cutting startup from 41 min to 75 s.

**On HTS's corpus, the gap to HTS is −14% at c1 and −18% at c8.** DFly accepts more of each draft on
sonnets (3.2–3.5 tokens per step) than on the real-task probe (2.7–2.8), so these numbers are higher than the
probe's. They're also below the earlier random-word c1 run (135). That run used `hy4bench.py`'s random words, which DFly
predicts unusually well, so it can't be compared to HTS. Of everything measured here, this table is the closest to HTS's method.

Step time explains the gap. 1,000 tokens at accept length 3.25–3.5 means about 290–310 steps per request.
At 33.4–33.8 ms per step that's 96–105 tok/s. Reaching 122 tok/s at the same acceptance would need about 28 ms per step.
The pieces measured here don't add up to 5 ms: all-reduce is ~1 ms per step (NCCL, P2P), and autotune is 0.
Two candidates are left untested:
1. HTS's image may have custom all-reduce working (crashes here at graph capture), which would save at most ~1 ms.
2. The FLASHINFER_MLA_SPARSE_SM120 metadata rebuild on every draft step.

A different host, or HTS's raw GenAI-Perf export, would tell which.

## Speed tuning (2026-12-02)

Method: one server restart per config, with a fixed probe that runs the same 8 real-task prompts at c1 and c8
(600 tokens out, greedy) plus uncached 8K/32K prefill. It also records DFly accept length and step time,
so a gain can be split into faster steps vs more tokens kept per step. Raw data: `.tmp/remote-fixes/sweep/sweep.jsonl`.

| Config | c1 tok/s/req | c1 step | c8 total | Verdict |
|---|---|---|---|---|
| Reference (DFly-5, no autotune, NCCL all-reduce) | 84.2–85.2 | 35.6–36.8 ms | 281–282 | baseline |
| **+ QK-norm/RoPE fusion + RoPE+KV-cat MLA fusion** | **86.4–88.0** | **33.4–34.0 ms** | **295–306** | **kept: −7% step time** |
| + RoPE+KV-cat fusion alone | 84.2 | 36.1 | 282 | no gain, so the QK-norm/RoPE fusion is the useful one |
| + fusion, DFly-4 | 84.8 | 33.1 | 296 | ≈ DFly-5; kept 5 |
| FlashInfer autotune on (40 min) | 84.6 | 35.9 | 294 | no gain: tuner saves 0 configs (see HTS-corpus section) |
| DFly-3 / 4 / 6 / 7 | 78.2 / 83.2 / 83.3 / 81.8 | 34.9 / 35.3 / 37.6 / 38.8 | 284 / 291 / 276 / 256 | 5 is best. Accept length only goes 2.57 → 2.89 while step time grows |
| `--async-scheduling` | 84.1 | 36.1 | 282 | no change |
| `--performance-mode interactivity` | 82.7 | 36.7 | 283 | no change |
| norm/quant/act fusion passes | 83.7 | 36.5 | 282 | no change |
| linear backend forced to FlashInfer b12x | 83.7 | 36.2 | 280 | no change; the auto choice (cute-dsl) is fine |
| `--max-num-batched-tokens 16384` | 83.5 | 36.7 | 291 | **prefill −41% at 8K** (4,440); keep 8192 |
| MoE `flashinfer_b12x` | — | — | — | fails: model sets `swiglu_limit=10.0`, which b12x doesn't clamp |
| MoE `flashinfer_cutedsl` | — | — | — | fails: "kernel does not support current device" (SM120) |
| Custom all-reduce | — | — | — | fails: `custom_all_reduce.cuh:166 'invalid argument'`, although P2P works |

What's left in decode, measured:
- **Content decides most of it.** DFly keeps 2.0 (prose) to 3.96 (code) of 6 tokens per step,
  so the same server runs 55–106 tok/s depending on the prompt. Draft length 5 is already the best setting.
- **All-reduce isn't the bottleneck.** NCCL over P2P takes 12.6 µs per call, about 1 ms of a 34 ms step,
  so a working custom all-reduce would gain at most about 3%.
- **Autotune gives no gain** on SM120 with the CUTLASS MoE path: it tunes for 38 min and then saves 0 configs,
  because the default tactics already win. It isn't stuck; the earlier runs were killed before it finished.
- The log notes "FLASHINFER_MLA_SPARSE_SM120 cannot update draft decode metadata in place", so every
  draft step rebuilds its attention metadata. That's a cost built into this image, and the remaining place to look.

## Not done / open

- These are not GenAI-Perf numbers. Rerun with `bench-ab.sh` on a host with Docker before quoting them against HTS.
- The tuned launcher is `/workspace/hy4/serve-direct.sh` on the remote (copy in
  `.tmp/remote-fixes/serve-direct.sh`). The repo's `serve.sh` now passes the same fusion by default
  (`COMPILATION_CONFIG`; set it to "" to turn it off). Not committed.
- 34 GiB KV at 256K was never benchmarked because of the OOM. Every number above comes from the 1M/16 GiB server.
