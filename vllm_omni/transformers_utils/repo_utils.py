# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Utilities for model repo interaction."""

import os
from dataclasses import dataclass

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


@dataclass(frozen=True)
class VerifiedSnapshot:
    """The Hub snapshot one startup's prefetch checked and downloaded.

    The startup that ran the check passes it to its own config discovery and
    stages, so they read the files that check verified instead of asking the
    Hub again for every config, file list and weight.
    """

    repo_id: str
    revision: str | None
    path: str
    files: tuple[str, ...]

    @classmethod
    def from_download(cls, repo_id: str, revision: str | None, path: str) -> "VerifiedSnapshot":
        files = tuple(os.path.join(root, name) for root, _, names in os.walk(path) for name in names)
        return cls(repo_id, revision, path, files)

    def local_path(self, repo_id: str, revision: str | None) -> str | None:
        """Return the snapshot directory for ``repo_id`` at ``revision``.

        Returns None for any other repo or revision, and once a file or blob
        of the snapshot is gone, so callers keep resolving the repo ID.
        """
        if (repo_id, revision) != (self.repo_id, self.revision):
            return None
        if not os.path.isdir(self.path) or not all(os.path.exists(path) for path in self.files):
            return None
        return self.path
