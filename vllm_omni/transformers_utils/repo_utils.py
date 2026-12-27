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


_verified_snapshots: dict[tuple[str, str | None], str] = {}


def record_verified_snapshot(repo_id: str, revision: str | None, snapshot_path: str) -> None:
    """Remember the snapshot directory a startup Hub check resolved ``repo_id`` to."""
    _verified_snapshots[(repo_id, revision)] = snapshot_path


def get_verified_snapshot(repo_id: str, revision: str | None) -> str | None:
    """Return the snapshot recorded for ``repo_id`` at ``revision``, if still on disk.

    Lets later startup steps read the files that check already verified
    instead of asking the Hub again for every config, file list and weight.
    """
    snapshot_path = _verified_snapshots.get((repo_id, revision))
    if snapshot_path is None or not os.path.isdir(snapshot_path):
        return None
    return snapshot_path
