# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""AR session state and attention views over Scheduler-reserved KV pages."""

from vllm_omni.experimental.ar_diffusion.kv_cache.config import ARDiffusionKVConfig
from vllm_omni.experimental.ar_diffusion.kv_cache.lifecycle import KVBackend, KVCacheLifecycle
from vllm_omni.experimental.ar_diffusion.kv_cache.manager import (
    ARDiffusionKVCache,
    ARDiffusionRequestAdapter,
    build_kv_config,
    compute_num_blocks,
)
from vllm_omni.experimental.ar_diffusion.kv_cache.paged import (
    ChunkWindowManager,
    ChunkWindowSpec,
    chunk_slot_mapping,
    compute_slot_mapping,
    pool_write_chunk,
    resident_block_ids,
)
from vllm_omni.experimental.ar_diffusion.kv_cache.paged_attention import (
    ARDiffusionPagedForwardContext,
    ARDiffusionPagedLayerContext,
    ARDiffusionPagedLayerInputs,
    ar_diffusion_paged_attention,
    paged_write_attn,
)

__all__ = [
    "ARDiffusionKVCache",
    "ARDiffusionKVConfig",
    "ARDiffusionPagedForwardContext",
    "ARDiffusionPagedLayerContext",
    "ARDiffusionPagedLayerInputs",
    "ARDiffusionRequestAdapter",
    "ChunkWindowManager",
    "ChunkWindowSpec",
    "KVBackend",
    "KVCacheLifecycle",
    "ar_diffusion_paged_attention",
    "build_kv_config",
    "chunk_slot_mapping",
    "compute_num_blocks",
    "compute_slot_mapping",
    "paged_write_attn",
    "pool_write_chunk",
    "resident_block_ids",
]
