#!/usr/bin/env py
"""Static verification for the optimized Hy4-flash NVFP4 stack.

Runs without Docker, CUDA or a GPU. Checks:
  1. vendored patch checksums
  2. unified-diff hunk line counts
  3. patch target paths exist in a vLLM checkout (if one is supplied)
  4. launch/benchmark scripts have valid bash syntax
  5. apply_patch.py self-test on a scratch file
"""
from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
HUNK = re.compile(r"@@ -(\d+),(\d+) \+(\d+),(\d+) @@")
DIFF_FILE = re.compile(r"^diff --git a/(\S+) b/(\S+)", re.M)
SKIP_PREFIX = ("---", "+++", "diff ", "index ", "new file", "deleted file",
               "similarity", "rename ", "Binary files")


def check_sha256sums() -> list[str]:
    errors: list[str] = []
    sums = ROOT / "vendor/hts/patches/SHA256SUMS"
    for line in sums.read_text().splitlines():
        digest, rel = line.split()
        path = ROOT / "vendor/hts" / rel
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != digest:
            errors.append(f"checksum mismatch: {rel}: expected {digest}, got {actual}")
    return errors


def check_patch(path: Path) -> list[str]:
    errors: list[str] = []
    old = new = 0
    for line in path.read_text().splitlines():
        m = HUNK.match(line)
        if m:
            if old or new:
                errors.append(f"{path.name}: previous hunk did not consume all lines")
            old, new = int(m.group(2)), int(m.group(4))
        elif line.startswith(SKIP_PREFIX):
            continue
        elif line.startswith("-"):
            old -= 1
        elif line.startswith("+"):
            new -= 1
        elif line.startswith(" "):
            old -= 1
            new -= 1
    if old or new:
        errors.append(f"{path.name}: hunk count mismatch old={old} new={new}")
    return errors


def check_targets(vllm_root: Path | None) -> list[str]:
    if vllm_root is None:
        return []
    errors: list[str] = []
    targets: set[str] = set()
    for patch in sorted((ROOT / "patches").glob("*.patch")):
        targets.update(DIFF_FILE.findall(patch.read_text())[0])
    for patch in sorted((ROOT / "vendor/upstream").glob("*-code.patch")):
        targets.update(DIFF_FILE.findall(patch.read_text())[0])
    for rel in sorted(targets):
        if not (vllm_root / rel).exists():
            errors.append(f"patch target missing in {vllm_root}: {rel}")
    return errors


def check_applier() -> list[str]:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        target = root / "vllm" / "sample.py"
        target.parent.mkdir(parents=True)
        target.write_text("# SPDX-License-Identifier: Apache-2.0\nold = 1\n")
        patch = root / "test.patch"
        patch.write_text(
            "diff --git a/vllm/sample.py b/vllm/sample.py\n"
            "--- a/vllm/sample.py\n"
            "+++ b/vllm/sample.py\n"
            "@@ -1,2 +1,2 @@\n"
            " # SPDX-License-Identifier: Apache-2.0\n"
            "-old = 1\n"
            "+new = 2\n"
        )
        proc = subprocess.run(
            [sys.executable, str(ROOT / "apply_patch.py"), str(patch), str(root), "1"],
            capture_output=True, text=True,
        )
        if proc.returncode or "new = 2" not in target.read_text():
            return [f"apply_patch.py self-test failed: {proc.stderr.strip()}"]
    return []


def check_shell() -> list[str]:
    if not shutil.which("bash"):
        return []
    errors: list[str] = []
    for rel in ("serve.sh", "bench-ab.sh", "docker-entrypoint.sh"):
        proc = subprocess.run(["bash", "-n", str(ROOT / rel)],
                              capture_output=True, text=True)
        if proc.returncode:
            errors.append(f"bash syntax: {rel}: {proc.stderr.strip()}")
    return errors


def main() -> int:
    vllm_root = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None
    errors = check_sha256sums() + check_shell() + check_applier()
    errors += check_targets(vllm_root)
    for patch in sorted((ROOT / "patches").glob("*.patch")):
        errors.extend(check_patch(patch))
    for patch in sorted((ROOT / "vendor/upstream").glob("*-code.patch")):
        errors.extend(check_patch(patch))
    if errors:
        for err in errors:
            print("FAIL:", err)
        return 1
    print("PASS: checksums, patch hunks, shell syntax, patch applier, targets"
          + (f" ({vllm_root})" if vllm_root else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
