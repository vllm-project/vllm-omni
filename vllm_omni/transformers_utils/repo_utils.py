# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Utilities for model repo interaction."""

import os

from huggingface_hub import HfApi

from vllm_omni.version import __version__ as VLLM_OMNI_VERSION

_hf_api: HfApi | None = None


def hf_api() -> HfApi:
    """Return a shared HfApi instance tagged with vLLM-Omni's library info."""
    global _hf_api
    if _hf_api is None:
        _hf_api = HfApi(
            library_name="vllm-omni",
            library_version=VLLM_OMNI_VERSION,
        )
    return _hf_api


_verified_snapshots: dict[tuple[str, str | None], tuple[str, tuple[str, ...]]] = {}


def clear_verified_snapshots() -> None:
    """Forget the snapshots recorded by earlier startups in this process."""
    _verified_snapshots.clear()


def record_verified_snapshot(repo_id: str, revision: str | None, snapshot_path: str) -> None:
    """Remember the snapshot directory a startup Hub check resolved ``repo_id`` to, and its files."""
    files = tuple(os.path.join(root, name) for root, _, names in os.walk(snapshot_path) for name in names)
    _verified_snapshots[(repo_id, revision)] = (snapshot_path, files)


def get_verified_snapshot(repo_id: str, revision: str | None) -> str | None:
    """Return the snapshot recorded for ``repo_id`` at ``revision``, if all its files are still on disk.

    Lets later startup steps read the files that check already verified
    instead of asking the Hub again for every config, file list and weight.
    A snapshot that lost a file or a blob since the check returns None, so
    callers keep resolving the repo ID.
    """
    entry = _verified_snapshots.get((repo_id, revision))
    if entry is None:
        return None
    snapshot_path, files = entry
    if not os.path.isdir(snapshot_path) or not all(os.path.exists(path) for path in files):
        return None
    return snapshot_path
