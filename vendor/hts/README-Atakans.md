# Atakans Hy4 Flash NVFP4

[Shared README](README.md) · [Avifenesh checkpoint](README-Avifenesh.md)

**Best results so far are for Atakans only.** These are measurements of [atakans/Hy4-flash-NVFP4 at revision `30f201a`](https://huggingface.co/atakans/Hy4-flash-NVFP4/tree/30f201acf0b4f9ba178817bcbc04ccfa3ec473f9) on two RTX PRO 6000 Blackwell Workstation Edition GPUs. Download the 164.7 GB checkpoint separately under the [Tencent Hy License](https://huggingface.co/tencent/Hy4-flash/blob/main/LICENSE).

## Best measured throughput so far

Isolated throughput on two RTX PRO 6000 GPUs · November 22, 2026

| Workload | Prompt tokens | Sessions | Per-session tok/s | Per-session ± | Aggregate tok/s | Aggregate ± |
|---|---:|---:|---:|---:|---:|---:|
| Prefill | 8K | 1 | 6,570.98 | 1% | **6,570.46** | 1% |
| Prefill | 32K | 1 | 6,899.71 | 2% | **6,899.29** | 2% |
| Decode | 512 | 1 | 124.06 | 5% | **121.94** | 5% |
| Decode | 512 | 2 | 109.19 | 6% | **209.33** | 10% |
| Decode | 512 | 4 | 92.83 | 7% | **335.05** | 14% |
| Decode | 512 | 8 | 76.07 | 4% | **534.72** | 4% |
| Decode | 512 | 12 | Pending | — | Pending | — |
| Decode | 512 | 16 | Pending | — | Pending | — |
| Decode | 512 | 32 | Pending | — | Pending | — |

**Configuration:** HTS default with the sliding-window attention index trim enabled and five-token greedy DFly configured. This summary shows single-session prefill and decode at each measured concurrency. Rates are eight-window averages. The ± columns show the largest observed percentage deviation, rounded up. [Full results and methods](#benchmark-results)

## Memory to provision

For this two-GPU, 256K configuration with Engram CPU offload, plan on **two 96 GB VRAM cards and a host with at least 96 GB of system RAM**. The November 22, 2026 steady-state spot check used the following resources.

| Resource | Observed on the tested setup |
|---|---|
| GPU VRAM | About **90 GiB used per card** on two RTX PRO 6000 Blackwell Workstation Edition GPUs. vLLM reported 51.67 GiB for model loading per GPU and was configured with 34 GiB of KV cache per GPU. |
| Host RAM | The inference container reported **82.7 GB (about 77 GiB)** of host memory. The host showed about 10 GiB of available RAM and 6.1 GiB of swap in use system-wide. |

These are snapshots of the tested configuration. Allow additional host RAM for other workloads or more headroom during loading and warm-up.

## Benchmark results

**Measured November 22, 2026 UTC** on two RTX PRO 6000 GPUs capped at 360 W each. Synthetic requests used `no_think` and provided no tool schemas. See the [separate tool calling and thinking spot checks](#use-tools-and-thinking-mode).

The tables report **uncached input tok/s during prefill** and **output tok/s after the first token during decode**. Sustained agentic throughput requires a workload that combines both phases and measures prompt-cache reuse.

### Prefill throughput

Each uncached prompt produces one output token. Per-session throughput divides input tokens by the sum of request times to first token. Aggregate throughput divides those tokens by wall time from the first request submission until every request has produced its first token. Gain uses the one-session result for the same prompt size and configuration.

| Base | Features enabled | Prompt tokens | Sessions | Per-session avg tok/s | Per-session range | Aggregate avg tok/s | Aggregate range | Aggregate gain vs 1 session |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Baseline | No speculation | 8K | 1 | Pending | Pending | Pending | Pending | Pending |
| Baseline | No speculation | 32K | 1 | Pending | Pending | Pending | Pending | Pending |
| HTS default | No speculation | 8K | 1 | 6,696.12 | 6,629.40–6,780.16 | 6,695.58 | 6,628.86–6,779.54 | Reference |
| HTS default | No speculation | 32K | 1 | 6,935.24 | 6,877.83–7,023.25 | 6,934.80 | 6,877.42–7,022.72 | Reference |
| Baseline | Greedy DFly (5 tokens) | 8K | 1 | 4,440.27 | 4,433.41–4,444.82 | 4,440.02 | 4,433.11–4,444.62 | Reference |
| Baseline | Greedy DFly (5 tokens) | 32K | 1 | 4,518.11 | 4,440.15–4,660.60 | 4,517.91 | 4,439.94–4,660.40 | Reference |
| HTS default | Greedy DFly (5 tokens) | 8K | 1 | 6,570.98 | 6,512.74–6,632.68 | 6,570.46 | 6,512.16–6,632.12 | Reference |
| HTS default | Greedy DFly (5 tokens) | 8K | 2 | 3,698.50 | 3,653.20–3,750.81 | 6,937.30 | 6,851.83–7,036.10 | +5.6% |
| HTS default | Greedy DFly (5 tokens) | 8K | 4 | 1,979.54 | 1,963.27–1,994.84 | 7,125.75 | 7,067.72–7,180.00 | +8.5% |
| HTS default | Greedy DFly (5 tokens) | 8K | 8 | 1,057.79 | 1,051.90–1,066.18 | 7,050.84 | 7,011.38–7,107.04 | +7.3% |
| HTS default | Greedy DFly (5 tokens) | 32K | 1 | 6,899.71 | 6,845.43–6,992.41 | 6,899.29 | 6,845.01–6,991.99 | Reference |
| HTS default | Greedy DFly (5 tokens) | 32K | 2 | 3,655.50 | 3,608.65–3,694.80 | 6,853.75 | 6,717.95–6,889.98 | -0.7% |
| HTS default | Greedy DFly (5 tokens) | 32K | 4 | 2,115.99 | 2,071.43–2,162.65 | 6,891.35 | 6,854.84–7,029.35 | -0.1% |
| HTS default | Greedy DFly (5 tokens) | 32K | 8 | 1,110.79 | 1,097.63–1,127.63 | 6,976.84 | 6,918.25–7,015.01 | +1.1% |

At 8K, four sessions gave the highest measured aggregate prefill rate, **7,125.75 tok/s (+8.5%)**, while per-session throughput fell to **1,979.54 tok/s**. The tested image has two-microbatch prefill overlap disabled. Once we implement microbatching, we’ll compare prefill throughput with overlap enabled and disabled at one and two concurrent sessions, and measure how much PCIe all-reduce latency interleaving hides.

The [GenAI-Perf runner](benchmarks/run_genai_perf.sh) salts each prefill request and checks vLLM counters before and after the run. A valid window requires zero prefix-cache hits and the expected request count.

### Decode throughput

Each request generates up to 1,000 output tokens. Per-session throughput divides output tokens after the first by the sum of the server’s first-to-last-token times. Aggregate throughput divides the same tokens by client wall time from the first output across all requests to the last.

| Base | Features enabled | Prompt tokens | Sessions | Per-session avg tok/s | Per-session range | Aggregate avg tok/s | Aggregate range |
|---|---|---:|---:|---:|---:|---:|---:|
| Baseline | No speculation | 512 | 1 | 52.39 | 52.37–52.41 | 51.90 | 51.89–51.92 |
| Baseline | No speculation | 512 | 2 | Pending | Pending | Pending | Pending |
| Baseline | No speculation | 512 | 4 | Pending | Pending | Pending | Pending |
| Baseline | No speculation | 512 | 8 | Pending | Pending | Pending | Pending |
| HTS default | No speculation | 512 | 1 | 52.64 | 52.63–52.67 | 52.31 | 52.29–52.33 |
| HTS default | No speculation | 512 | 2 | 46.45 | 46.39–46.49 | 92.16 | 92.04–92.23 |
| HTS default | No speculation | 512 | 4 | 43.17 | 43.11–43.26 | 170.56 | 170.31–170.90 |
| HTS default | No speculation | 512 | 8 | 38.16 | 38.06–38.26 | 298.48 | 297.58–299.39 |
| Baseline | Greedy DFly (5 tokens) | 512 | 1 | 116.18 | 110.45–120.22 | 113.57 | 108.08–117.47 |
| Baseline | Greedy DFly (5 tokens) | 512 | 2 | 95.09 | 91.67–101.49 | 178.87 | 171.11–186.55 |
| Baseline | Greedy DFly (5 tokens) | 512 | 4 | 75.97 | 67.68–81.41 | 271.64 | 247.13–286.83 |
| Baseline | Greedy DFly (5 tokens) | 512 | 8 | 68.28 | 66.09–70.43 | 473.08 | 435.08–496.91 |
| HTS default | Greedy DFly (5 tokens) | 512 | 1 | 124.06 | 119.47–129.90 | 121.94 | 117.57–127.62 |
| HTS default | Greedy DFly (5 tokens) | 512 | 2 | 109.19 | 102.94–114.06 | 209.33 | 190.14–218.47 |
| HTS default | Greedy DFly (5 tokens) | 512 | 4 | 92.83 | 87.01–95.33 | 335.05 | 290.43–360.17 |
| HTS default | Greedy DFly (5 tokens) | 512 | 8 | 76.07 | 73.67–78.85 | 534.72 | 523.40–556.07 |

### Key for the prefill and decode tables

- **Baseline** uses the pinned vLLM image with the six adapted compatibility overlays [listed in the shared README](README.md#included-third-party-patches) and the HTS sliding-window attention (SWA) index trim disabled via `HY4_SWA_TRIM=0`.
- **HTS default** uses the same compatibility overlays with the HTS SWA index trim enabled. The trim is the only HTS optimization that differs between the two bases in this sweep.
- **No speculation** disables speculative decoding. **Greedy DFly (5 tokens)** enables greedy speculative decoding with up to five draft tokens per step on either base.
- **Sessions** is the configured request concurrency. Each window ran eight requests at 1, 2, and 4 sessions and 16 at 8 sessions. Prompt sizes are nominal. Decode used up to 1,000 output tokens per request.
- **Average** is the arithmetic mean across eight measurement windows after two warm-up windows. **Range** is the observed minimum–maximum in tok/s across those same windows. **Pending** means verified figures are unavailable for that configuration.

### SWA trim comparison

**Pending.** Updated matched SWA trim measurements are coming soon.

### Benchmark tools

Use the [GenAI-Perf runner](benchmarks/run_genai_perf.sh) on an otherwise idle server. Set `CONCURRENCY=12` to test 12 client sessions. This defaults to 24 requests per invocation. Prefill checks require Node.js and curl on the benchmark host. For a quick API check, use the [prefill smoke-test client](benchmarks/swa_prefill.py). See the [release checks](RELEASE-CHECK.md) for image provenance.

## Build and run

Use Docker with NVIDIA Container Toolkit, the Hugging Face CLI, and OpenSSL. For Podman, configure NVIDIA CDI and replace `--gpus all` with `--device nvidia.com/gpu=all`. The image is built locally and has no registry release.

1. Clone the inference source and build the image.

   ```bash
   git clone https://huggingface.co/high-tech-system/Hy4-flash-NVFP4-vLLM-SM120
   cd Hy4-flash-NVFP4-vLLM-SM120
   docker build --pull=false -t hts-vllm-hy4-flash:atakans-30f201a .
   ```

2. Download the tested checkpoint revision.

   ```bash
   hf download atakans/Hy4-flash-NVFP4 \
     --revision 30f201acf0b4f9ba178817bcbc04ccfa3ec473f9 \
     --local-dir ./models/Hy4-flash-NVFP4-atakans
   ```

3. Generate the API key locally and launch the OpenAI-compatible server. The documented setup uses FP8 DS MLA KV cache, BF16 compute, and Engram CPU offload. The runtime uses UID 10001 and stores writable Hugging Face and kernel caches under `/home/hts`.

   ```bash
   MODEL_DIR="$PWD/models/Hy4-flash-NVFP4-atakans"
   export VLLM_API_KEY="$(openssl rand -hex 32)"

   docker run --rm --gpus all --ipc=host \
     --publish 127.0.0.1:8000:8000 \
     --env VLLM_API_KEY \
     --volume "$MODEL_DIR:/model:ro" \
     hts-vllm-hy4-flash:atakans-30f201a \
     /model \
     --served-model-name hy4-flash \
     --host 0.0.0.0 --port 8000 \
     --tensor-parallel-size 2 \
     --dtype bfloat16 \
     --max-model-len 262144 --scheduler-reserve-full-isl \
     --max-num-seqs 32 \
     --max-num-batched-tokens 8192 \
     --kv-cache-memory-bytes 34G \
     --gpu-memory-utilization 0.95 \
     --reasoning-parser hy_v4 \
     --enable-auto-tool-choice --tool-call-parser hy_v4 \
     --engram-config '{"cpu_offload":true}'
   ```

4. Verify the server lists `hy4-flash` using the generated key.

   ```bash
   curl --fail-with-body http://127.0.0.1:8000/v1/models \
     -H "Authorization: Bearer $VLLM_API_KEY"
   ```

The image entrypoint supplies the same Hy4 parser flags when the model path is the first argument. Keep the service bound to loopback unless you configure network access controls. Health routes such as `/health` remain unauthenticated.

### Context, KV cache, and request queueing

The launch command uses a **256K prompt-plus-generation limit (262,144 tokens)** and a fixed **34 GiB KV-cache budget per GPU** on two RTX PRO 6000 GPUs. On November 22, 2026, vLLM reported **3,277,817 KV-cache tokens** and **12.50× concurrency at full context** for both no-speculation and five-token greedy DFly. That is roughly 12 concurrent sessions at the full 256K limit by the engine's estimate. Actual capacity depends on request lengths and cache pressure. These settings are a starting point. Final benchmarking will tune context, cache budget, and concurrency under representative workloads.

The launch command enables **full-input KV admission** with `--scheduler-reserve-full-isl`. vLLM allocates KV blocks as requests run and keeps a request waiting if its input will not fit or all running slots are occupied. `--max-num-seqs 32` caps the running slots. Output tokens grow the allocation during generation, so decode can still trigger preemption. To cap the API backlog, configure `--max-num-queued-reqs` for waiting plus running requests or `--max-num-queued-tokens` for pending prefill tokens. Requests over those configured limits receive HTTP 503.

### Use tools and thinking mode

Send tool schemas with each OpenAI-compatible chat request. The server parses tool calls. Your client executes each requested function and sends its result back as a `role: "tool"` message with the matching `tool_call_id`, retaining the assistant's tool-call message in the conversation.

This request checks automatic tool calling with thinking enabled. It should return a structured `message.tool_calls` entry and `finish_reason: "tool_calls"`.

```bash
curl --fail-with-body --silent --show-error http://127.0.0.1:8000/v1/chat/completions \
  -H "Authorization: Bearer $VLLM_API_KEY" -H 'Content-Type: application/json' \
  --data-binary @- <<'JSON'
{
  "model": "hy4-flash",
  "messages": [{"role": "user", "content": "Call get_weather to look up the current weather in Example City."}],
  "tools": [{
    "type": "function",
    "function": {
      "name": "get_weather",
      "description": "Look up current weather for a city",
      "parameters": {
        "type": "object",
        "properties": {"city": {"type": "string"}},
        "required": ["city"]
      }
    }
  }],
  "tool_choice": "auto",
  "chat_template_kwargs": {"reasoning_effort": "high"},
  "temperature": 0,
  "max_tokens": 512
}
JSON
```

The checkpoint's chat template defaults to `high` and accepts `high`, `max`, and `no_think` in `chat_template_kwargs.reasoning_effort`. The reasoning parser returns generated reasoning in `message.reasoning` when present. To test thinking on its own, send a chat request with `reasoning_effort: "high"` and omit `tools`. The isolated benchmark requests above use `no_think`.

**Spot-checked November 22, 2026.** On the 256K serving configuration with five-token greedy DFly, the example returned a structured `get_weather` call with the requested city argument and `finish_reason: "tool_calls"`. A separate `high` request returned a populated `message.reasoning` field and the correct final answer.

## Feature checks

Status for this checkpoint. See [shared work in development](README.md#work-in-development) for the project-wide work.

| Feature | Status |
| --- | --- |
| Checkpoint load and generation | Verified in the benchmark setup. |
| SWA index trim | Exercised in uncached 8K and 32K runs. Full-model trim-on/off equivalence remains open. |
| Static type checking | In progress in the shared source. |
| Function-level unit tests | Coverage is in progress in the shared source. |
| Greedy DFly | Five-draft configuration measured in serving runs. |
| Probabilistic DFly | Preliminary serving comparisons ran November 21, 2026. Sampler correctness and matched quality comparisons remain open. |
| Two-microbatch prefill overlap | An experimental run interleaved two prefills on November 21, 2026. Correctness and speedup remain open. |
| NVFP4 Engram tables | Pending. Published benchmarks used FP8 Engram tables. |
| Concurrency benchmarks | Results are available for measured cases. See the tables above. |

### Speculative decoding and SWA validation

The adapted DFly path drafts up to five tokens per decoding step with the greedy benchmark setting. The target model verifies the draft before tokens are emitted. The benchmark key lists the modes used in each comparison.

On November 21, 2026, a CPU differential check compared the original and overlaid greedy query paths across 108 synthetic combinations of batch size, query width, and seed, including inactive rows. Returned token IDs and the previous-token input at each draft step matched. The November 22 serving sweep also checked that requests completed at the reported concurrency and used server token counters and raw stream timestamps to calculate decode rates. These checks cover query-level behavior and benchmark integrity. Full-model token equivalence and probabilistic sampler qualification remain open.

Uncached 8K and 32K serving runs exercised the trim-enabled path. Full-model output equivalence between trim on and off is still open.

