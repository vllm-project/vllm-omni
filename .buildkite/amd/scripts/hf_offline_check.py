#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Exit 0 when every listed Hugging Face model has a complete cached snapshot.

``run-amd-test.sh`` then runs the step with ``HF_HUB_OFFLINE=1``. Loading a
cached model still asks the Hub for its file list: vLLM's ``list_repo_files``
calls the API for any repo id that is not a local path, so a Hub or DNS outage
fails a test whose weights are already on disk. In offline mode the same
lookups are answered from the cache.

A model that is not cached, or has a download in progress, exits 1 and the
step keeps network access, so a new or evicted model is downloaded as before.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path


def missing_reason(repo_id: str) -> str | None:
    """Why ``repo_id`` cannot be served from the cache, or ``None`` if it can."""
    from huggingface_hub import snapshot_download

    try:
        snapshot = Path(snapshot_download(repo_id, local_files_only=True))
    except Exception as exc:
        return f"not in the local cache ({type(exc).__name__})"
    # snapshots/<revision> sits next to blobs/, where a partial download leaves
    # ``<hash>.incomplete``.
    if any((snapshot.parents[1] / "blobs").glob("*.incomplete")):
        return "has an incomplete download"
    return None


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repo_ids", nargs="*", help="Hugging Face repo ids; defaults to $VLLM_CI_HF_OFFLINE_MODELS")
    args = parser.parse_args(argv)
    repo_ids = args.repo_ids or os.environ.get("VLLM_CI_HF_OFFLINE_MODELS", "").split()
    if not repo_ids:
        return 1
    status = 0
    for repo_id in repo_ids:
        reason = missing_reason(repo_id)
        print(f"[hf-offline] {repo_id}: {reason or 'cached'}")
        if reason is not None:
            status = 1
    return status


if __name__ == "__main__":
    sys.exit(main())
