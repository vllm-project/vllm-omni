# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native vLLM KV cache group fixtures shared by tests."""

from collections.abc import Iterable

from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
from vllm.v1.kv_cache_interface import KVCacheGroup, KVCacheSpec


def full_attention_group(layer_names: Iterable[str], spec: KVCacheSpec) -> KVCacheGroup:
    """One full-attention group whose layers all share ``spec``."""
    return KVCacheGroup.from_layers(dict.fromkeys(layer_names, FullAttentionManager.layer_config(spec)))
