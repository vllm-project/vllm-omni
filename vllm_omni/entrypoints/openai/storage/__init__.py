# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Pluggable storage backend for generated artifacts (e.g. video files).

Public surface: the ``StorageBackend`` contract, local filesystem
implementations, and the shared ``STORAGE_MANAGER`` instance.
"""

from vllm_omni.entrypoints.openai.storage.base import (
    BaseStorageHandle,
    FileStorageHandle,
    SaveContext,
    StorageBackend,
)
from vllm_omni.entrypoints.openai.storage.factory import STORAGE_MANAGER, get_storage_manager
from vllm_omni.entrypoints.openai.storage.local import (
    LocalStorageManager,
    LocalStorageTTLManager,
)

__all__ = [
    # base
    "BaseStorageHandle",
    "FileStorageHandle",
    "SaveContext",
    "StorageBackend",
    # local implementations
    "LocalStorageManager",
    "LocalStorageTTLManager",
    # factory / instance
    "get_storage_manager",
    "STORAGE_MANAGER",
]
