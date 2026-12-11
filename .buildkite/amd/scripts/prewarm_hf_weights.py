#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Read cached Hugging Face weight files into the page cache before a job's tests.

MI300 pods read checkpoints from a network-backed ``HF_HOME``. On slow days a
cold 60 GiB Qwen3-Omni checkpoint takes 500-750 s to load, which lands inside
the 600 s stage and 900 s orchestrator startup timeouts, while a second server
in the same job loads it in seconds from the page cache. Reading the weight
files once before pytest moves that cost out of the startup timeouts.

The step is best effort: a model that is not cached, an unreadable file, or an
exhausted time budget is reported and skipped, and the script always exits 0.
The tests then load and, where needed, download the model as before.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from collections.abc import Iterable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth")
CHUNK_BYTES = 16 << 20


def snapshot_dir(repo_id: str) -> Path | None:
    """Return the cached snapshot of ``repo_id`` without network access."""
    from huggingface_hub import snapshot_download

    try:
        return Path(snapshot_download(repo_id, local_files_only=True))
    except Exception as exc:  # Not cached, or an incomplete cache entry.
        print(f"[prewarm] {repo_id}: not in the local cache ({type(exc).__name__}); skipping")
        return None


def weight_files(root: Path) -> list[Path]:
    """Weight files under a snapshot, resolved to their blobs, largest first."""
    files = {p.resolve() for p in root.rglob("*") if p.name.endswith(WEIGHT_SUFFIXES) and p.is_file()}
    return sorted(files, key=lambda p: p.stat().st_size, reverse=True)


def read_file(path: Path, deadline: float) -> int:
    """Read ``path`` sequentially until EOF or ``deadline``; return bytes read."""
    done = 0
    with open(path, "rb", buffering=0) as handle:
        while time.monotonic() < deadline:
            chunk = handle.read(CHUNK_BYTES)
            if not chunk:
                break
            done += len(chunk)
    return done


def prewarm(repo_ids: Iterable[str], *, budget_s: float, workers: int) -> int:
    """Read every cached weight file of ``repo_ids``; return the bytes read."""
    start = time.monotonic()
    deadline = start + budget_s
    total = 0
    for repo_id in repo_ids:
        root = snapshot_dir(repo_id)
        if root is None:
            continue
        files = weight_files(root)
        size = sum(p.stat().st_size for p in files)
        repo_start = time.monotonic()
        with ThreadPoolExecutor(max_workers=workers) as pool:
            done = sum(pool.map(lambda p: read_file(p, deadline), files))
        elapsed = time.monotonic() - repo_start
        total += done
        rate = done / elapsed / (1 << 30) if elapsed > 0 else 0.0
        status = "complete" if done == size else "partial (time budget)"
        print(
            f"[prewarm] {repo_id}: {status}, {done / (1 << 30):.1f}/{size / (1 << 30):.1f} GiB "
            f"in {len(files)} files, {elapsed:.0f} s ({rate:.2f} GiB/s)"
        )
        if time.monotonic() >= deadline:
            print(f"[prewarm] time budget of {budget_s:.0f} s used; remaining models are left cold")
            break
    return total


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo_ids", nargs="*", help="Hugging Face repo ids; defaults to $VLLM_CI_PREWARM_HF_MODELS")
    parser.add_argument("--budget-s", type=float, default=float(os.environ.get("VLLM_CI_PREWARM_BUDGET_S", "600")))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)
    repo_ids = args.repo_ids or os.environ.get("VLLM_CI_PREWARM_HF_MODELS", "").split()
    if not repo_ids:
        return 0
    print(f"--- Prewarm Hugging Face weights: {' '.join(repo_ids)}")
    try:
        prewarm(repo_ids, budget_s=args.budget_s, workers=args.workers)
    except Exception as exc:  # Best effort: never fail the job here.
        print(f"[prewarm] skipped after {type(exc).__name__}: {exc}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
