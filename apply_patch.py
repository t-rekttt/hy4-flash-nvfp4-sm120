#!/usr/bin/env python3
"""Minimal unified-diff applier for Docker images without git/patch.

Usage: python apply_patch.py <patch-file> <root-dir> [strip-components]

`strip` removes leading components from the diff path (``a/vllm/foo.py``
with strip=1 gives ``vllm/foo.py``). The remainder is joined to root-dir.

Each hunk is placed by matching its context and removed lines, searching the
whole file and taking the match nearest the header line. A hunk that matches
nowhere stops the run with an error instead of writing a corrupted file.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

HUNK = re.compile(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def parse(text: str) -> dict[str, list[tuple[int, list[str]]]]:
    result: dict[str, list[tuple[int, list[str]]]] = {}
    lines = text.splitlines()
    target: str | None = None
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("--- "):
            target = line[4:].split("\t")[0]
            i += 1
            continue
        if line.startswith(("+++ ", "diff ", "index ", "new file", "deleted file")):
            i += 1
            continue
        m = HUNK.match(line)
        if m and target:
            old = int(m.group(1)) - 1
            body: list[str] = []
            i += 1
            while i < len(lines) and not lines[i].startswith(("@@", "diff ", "--- ", "+++ ")):
                body.append(lines[i])
                i += 1
            result.setdefault(target, []).append((old, body))
            continue
        i += 1
    return result


def apply_one(path: str, hunks: list[tuple[int, list[str]]], root: Path, strip: int) -> None:
    parts = Path(path).parts[strip:]
    target = root.joinpath(*parts)
    lines = target.read_text().splitlines(keepends=True)
    # Apply bottom-up so the positions of earlier hunks stay valid.
    for old, body in sorted(hunks, key=lambda hunk: hunk[0], reverse=True):
        before = [item[1:] for item in body if item[:1] in (" ", "-") or item == ""]
        after = [item[1:] for item in body if item[:1] in (" ", "+") or item == ""]
        stripped = [line.rstrip("\r\n") for line in lines]
        candidates = [
            start
            for start in range(len(lines) - len(before) + 1)
            if stripped[start : start + len(before)] == before
        ]
        if not candidates:
            raise SystemExit(f"hunk at line {old + 1} does not apply to {target}")
        start = min(candidates, key=lambda candidate: abs(candidate - old))
        lines[start : start + len(before)] = [line + "\n" for line in after]
    target.write_text("".join(lines))
    print(f"patched {target} ({len(hunks)} hunks)")


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__)
        return 2
    patch = Path(sys.argv[1]).resolve()
    root = Path(sys.argv[2]).resolve()
    strip = int(sys.argv[3]) if len(sys.argv) > 3 else 1
    for target, hunks in parse(patch.read_text()).items():
        apply_one(target, hunks, root, strip)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
