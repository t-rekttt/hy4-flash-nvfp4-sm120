#!/usr/bin/env python3
"""Small OpenAI-compatible client-side prefill screen for SWA A/B runs.

Prompt file: one complete, distinct prompt per line. Use one file per target
prompt length. The server's prompt_tokens field is reported so token counts
are explicit; request wall time includes HTTP and the one-token completion. A
single TCP/TLS connection is established before samples and reused so repeated
connection setup is excluded from the measured request intervals.
"""

import argparse
import http.client
import json
import os
import statistics
import time
from urllib.parse import urlsplit


class ChatCompletionsClient:
    """Reuse one HTTP connection so samples exclude repeated TCP/TLS setup."""

    def __init__(self, url, timeout, api_key=None):
        try:
            parsed = urlsplit(url)
            port = parsed.port
            host_port = parsed.netloc.rsplit("@", 1)[-1]
            if host_port.endswith(":"):
                raise ValueError("port is empty")
        except ValueError as exc:
            raise SystemExit(f"--url is invalid: {exc}") from exc
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            raise SystemExit("--url must be an absolute http:// or https:// URL")
        self.target = parsed.path or "/"
        self.api_key = api_key
        if parsed.query:
            self.target += "?" + parsed.query
        connection_type = (
            http.client.HTTPSConnection if parsed.scheme == "https"
            else http.client.HTTPConnection
        )
        self.connection = connection_type(parsed.hostname, port, timeout=timeout)

    def connect(self):
        """Establish the TCP/TLS connection outside measured request intervals."""
        try:
            self.connection.connect()
        except (OSError, http.client.HTTPException) as exc:
            self.connection.close()
            raise SystemExit(f"connection failed: {exc}") from exc

    def request(self, payload):
        body = json.dumps(payload).encode("utf-8")
        start = time.perf_counter()
        try:
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            self.connection.request(
                "POST", self.target, body=body,
                headers=headers,
            )
            response = self.connection.getresponse()
            response_body = response.read()
            elapsed = time.perf_counter() - start
            if response.status < 200 or response.status >= 300:
                detail = response_body[:200].decode("utf-8", "replace")
                raise ValueError(f"HTTP status {response.status}: {detail}")
            if response.will_close:
                raise ValueError(
                    "server closed the keep-alive connection; the next request "
                    "would repeat connection setup inside its measured interval"
                )
            result = json.loads(response_body)
            if not isinstance(result, dict):
                raise ValueError("response must be a JSON object")
            usage = result.get("usage")
            if not isinstance(usage, dict):
                raise ValueError("response has no usage object")
            tokens = usage.get("prompt_tokens")
            if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens <= 0:
                raise ValueError("response has no valid usage.prompt_tokens")
        except (OSError, http.client.HTTPException, ValueError) as exc:
            self.connection.close()
            raise SystemExit(f"request failed: {exc}") from exc

        return tokens / elapsed, tokens, elapsed

    def close(self):
        self.connection.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompt_file", help="UTF-8 file, one distinct prompt per line")
    parser.add_argument("--url", default="http://127.0.0.1:8000/v1/chat/completions")
    parser.add_argument("--model", default="hy4-flash")
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()
    if args.warmups < 0 or args.repeats < 1:
        parser.error("--warmups must be nonnegative and --repeats must be positive")

    with open(args.prompt_file, encoding="utf-8") as source:
        prompts = [line.strip() for line in source if line.strip()]
    required = args.warmups + args.repeats
    if len(prompts) < required:
        parser.error(f"need at least {required} distinct prompts in {args.prompt_file}")

    client = ChatCompletionsClient(
        args.url, args.timeout, api_key=os.environ.get("VLLM_API_KEY")
    )
    samples = []
    try:
        client.connect()
        for index, prompt in enumerate(prompts[:required]):
            rate, tokens, elapsed = client.request(
                {
                    "model": args.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 1,
                    "temperature": 0,
                }
            )
            label = "warmup" if index < args.warmups else "measured"
            print(f"{label} {index + 1}: prompt_tokens={tokens} elapsed_s={elapsed:.4f} prompt_tok_s={rate:.1f}")
            if index >= args.warmups:
                samples.append(rate)
    finally:
        client.close()
    print(f"median_prompt_tok_s={statistics.median(samples):.1f} repeats={len(samples)}")


if __name__ == "__main__":
    main()
