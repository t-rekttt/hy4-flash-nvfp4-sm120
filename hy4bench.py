#!/usr/bin/env python3
"""Streaming chat benchmark that mirrors the HTS GenAI-Perf settings.

Every request is a unique random prompt (so no prefix-cache hits), sent to
/v1/chat/completions with temperature 0, ignore_eos and reasoning_effort
no_think. Token counts come from the server's usage block, not estimates.

  hy4bench.py run --isl 8192 --osl 1 --concurrency 1 --requests 4 --warmup 1
  hy4bench.py mixed --long-isl 262144 --decode-concurrency 8 --decode-osl 1000
"""
from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import string
import time

import aiohttp

URL = "http://127.0.0.1:8000"
MODEL = "hy4-flash"
TIMEOUT = aiohttp.ClientTimeout(total=7200)
_words_per_token: float | None = None


def _words(n: int, rng: random.Random) -> str:
    letters = string.ascii_lowercase
    return " ".join(
        "".join(rng.choice(letters) for _ in range(rng.randint(3, 7))) for _ in range(n)
    )


async def _count_tokens(session: aiohttp.ClientSession, text: str) -> int:
    body = {"model": MODEL, "messages": [{"role": "user", "content": text}]}
    async with session.post(f"{URL}/tokenize", json=body) as r:
        r.raise_for_status()
        return (await r.json())["count"]


async def make_prompt(session: aiohttp.ClientSession, tokens: int, seed: int) -> str:
    """Random-word prompt whose chat-templated length is close to `tokens`."""
    global _words_per_token
    rng = random.Random(seed)
    if _words_per_token is None:
        sample = _words(4000, random.Random(1))
        _words_per_token = 4000 / await _count_tokens(session, sample)
    salt = f"[{seed}-{rng.random()}] "
    text = salt + _words(max(1, int(tokens * _words_per_token)), rng)
    # One correction pass keeps long prompts within ~0.5% of the target.
    actual = await _count_tokens(session, text)
    if abs(actual - tokens) > max(16, tokens // 200):
        n = max(1, int(tokens * _words_per_token * tokens / actual))
        text = salt + _words(n, rng)
    return text


async def one_request(session, prompt: str, osl: int) -> dict:
    body = {
        "model": MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": osl,
        "temperature": 0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"reasoning_effort": "no_think"},
    }
    start = time.perf_counter()
    first = None
    chunks = 0
    usage = {}
    error = None
    try:
        async with session.post(f"{URL}/v1/chat/completions", json=body) as r:
            if r.status != 200:
                return {"error": f"HTTP {r.status}: {(await r.text())[:300]}"}
            async for raw in r.content:
                line = raw.decode().strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                obj = json.loads(data)
                if obj.get("usage"):
                    usage = obj["usage"]
                for ch in obj.get("choices") or []:
                    d = ch.get("delta") or {}
                    if d.get("content") or d.get("reasoning_content") or d.get("reasoning"):
                        if first is None:
                            first = time.perf_counter()
                        chunks += 1
    except Exception as exc:  # noqa: BLE001 - report every failure
        error = repr(exc)
    end = time.perf_counter()
    out = usage.get("completion_tokens", 0)
    ttft = (first or end) - start
    res = {
        "start": start,
        "end": end,
        "ttft": ttft,
        "e2e": end - start,
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "output_tokens": out,
        "chunks": chunks,
    }
    if out > 1 and first is not None:
        res["tpot"] = (end - first) / (out - 1)
        res["decode_tps"] = (out - 1) / (end - first)
    if error:
        res["error"] = error
    return res


async def run_load(session, isl, osl, concurrency, requests, seed0):
    prompts = [await make_prompt(session, isl, seed0 + i) for i in range(requests)]
    queue = list(enumerate(prompts))
    results = []

    async def worker():
        while queue:
            _, p = queue.pop(0)
            results.append(await one_request(session, p, osl))

    t0 = time.perf_counter()
    await asyncio.gather(*(worker() for _ in range(concurrency)))
    wall = time.perf_counter() - t0
    return results, wall


def summarize(results, wall, isl, osl, concurrency):
    ok = [r for r in results if "error" not in r]
    errs = [r["error"] for r in results if "error" in r]
    s = {
        "isl_target": isl,
        "osl": osl,
        "concurrency": concurrency,
        "requests": len(results),
        "errors": errs,
        "wall_s": round(wall, 2),
    }
    if not ok:
        return s
    pt = [r["prompt_tokens"] for r in ok]
    ttft = [r["ttft"] for r in ok]
    s["prompt_tokens_mean"] = round(statistics.mean(pt))
    s["ttft_mean_s"] = round(statistics.mean(ttft), 3)
    s["ttft_p50_s"] = round(statistics.median(ttft), 3)
    s["prefill_tps_per_req"] = round(statistics.mean(p / t for p, t in zip(pt, ttft)), 1)
    total_out = sum(r["output_tokens"] for r in ok)
    s["output_tokens_total"] = total_out
    tp = [r for r in ok if "tpot" in r]
    if tp:
        s["tpot_mean_ms"] = round(1000 * statistics.mean(r["tpot"] for r in tp), 2)
        s["decode_tps_per_req"] = round(statistics.mean(r["decode_tps"] for r in tp), 1)
        s["output_tps_aggregate"] = round(total_out / wall, 1)
    return s


async def cmd_run(a):
    async with aiohttp.ClientSession(timeout=TIMEOUT) as session:
        if a.warmup:
            await run_load(session, a.isl, a.osl, a.concurrency, a.warmup, 900000 + a.seed)
        results, wall = await run_load(session, a.isl, a.osl, a.concurrency, a.requests, a.seed)
    s = summarize(results, wall, a.isl, a.osl, a.concurrency)
    s["label"] = a.label
    print(json.dumps(s))


async def cmd_mixed(a):
    """Long prefill landing while `decode_concurrency` streams are decoding."""
    async with aiohttp.ClientSession(timeout=TIMEOUT) as session:
        long_prompt = await make_prompt(session, a.long_isl, a.seed)
        dec_prompts = [await make_prompt(session, 512, a.seed + 1 + i) for i in range(a.decode_concurrency)]
        dec_tasks = [
            asyncio.create_task(one_request(session, p, a.decode_osl)) for p in dec_prompts
        ]
        await asyncio.sleep(a.long_delay)
        long_res = await one_request(session, long_prompt, a.long_osl)
        dec_res = await asyncio.gather(*dec_tasks)
    ok = [r for r in dec_res if "error" not in r]
    out = {
        "label": a.label,
        "long": {
            k: (round(v, 3) if isinstance(v, float) else v)
            for k, v in long_res.items()
            if k not in ("start", "end")
        },
        "decode_streams": len(dec_res),
        "decode_errors": [r["error"] for r in dec_res if "error" in r],
    }
    if "error" not in long_res and long_res.get("prompt_tokens"):
        out["long"]["prefill_tps"] = round(long_res["prompt_tokens"] / long_res["ttft"], 1)
    if ok:
        out["decode_tps_per_stream_mean"] = round(
            statistics.mean(r.get("decode_tps", 0) for r in ok), 1
        )
        out["decode_tps_per_stream_min"] = round(min(r.get("decode_tps", 0) for r in ok), 1)
        out["decode_output_tokens"] = sum(r["output_tokens"] for r in ok)
        span = max(r["end"] for r in ok) - min(r["start"] for r in ok)
        out["decode_aggregate_tps"] = round(out["decode_output_tokens"] / span, 1)
        # Decode throughput only while the long prefill was running.
        ls, lf = long_res["start"], long_res["start"] + long_res["ttft"]
        out["long_prefill_window_s"] = round(lf - ls, 2)
    print(json.dumps(out))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--isl", type=int, required=True)
    r.add_argument("--osl", type=int, required=True)
    r.add_argument("--concurrency", type=int, default=1)
    r.add_argument("--requests", type=int, default=4)
    r.add_argument("--warmup", type=int, default=1)
    r.add_argument("--seed", type=int, default=20261121)
    r.add_argument("--label", default="")
    m = sub.add_parser("mixed")
    m.add_argument("--long-isl", type=int, required=True)
    m.add_argument("--long-osl", type=int, default=64)
    m.add_argument("--long-delay", type=float, default=5.0)
    m.add_argument("--decode-concurrency", type=int, default=8)
    m.add_argument("--decode-osl", type=int, default=2000)
    m.add_argument("--seed", type=int, default=777000)
    m.add_argument("--label", default="")
    a = p.parse_args()
    asyncio.run(cmd_run(a) if a.cmd == "run" else cmd_mixed(a))


if __name__ == "__main__":
    main()
