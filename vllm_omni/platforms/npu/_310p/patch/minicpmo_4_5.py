# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Patch the MiniCPM-o 4.5 thinker for the 310P NPU path.

``vllm_ascend._310p.ops.rotary_embedding.AscendRotaryEmbedding310`` applies
RoPE with ``npu_apply_rotary_pos_emb`` and takes the cos/sin pair from module
globals that ``set_cos_and_sin`` fills once per runner.  That allocator skips
multimodal models (``not is_vl_model(vllm_config)``), because their text config
may need M-RoPE instead of a single shared table.  MiniCPM-o 4.5 is a VL model
whose text stack is ordinary Qwen3 RoPE, so the globals stay ``None`` and the
first forward aborts inside the kernel:

    npu_apply_rotary_pos_emb failed: Check cos != nullptr failed (161001)

The patch keeps the fused 310P kernel but derives cos/sin from the layer's own
``cos_sin_cache`` whenever the shared slices are not present, using the same
layout ``update_cos_sin`` writes.  The math is identical to the prepared-slice
path, so no accuracy trade-off is involved.
"""

from __future__ import annotations

from typing import Any

import torch
from vllm.logger import init_logger

logger = init_logger(__name__)

_PATCHED = False
_ORIGINAL_FORWARD_OOT: Any = None


def _cos_sin_from_cache(
    cache: torch.Tensor, positions: torch.Tensor, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expand an interleaved ``[cos | sin]`` cache row into full-dim cos/sin.

    ``RotaryEmbedding`` stores each row as ``cat(cos, sin)`` over half the
    rotary width.  ``npu_apply_rotary_pos_emb`` wants the full width
    (``[cos, cos]`` / ``[sin, sin]``), which is exactly what ``update_cos_sin``
    builds into the runner-owned buffers.
    """
    if cache.device != positions.device:
        cache = cache.to(positions.device)
    if cache.dtype != dtype:
        cache = cache.to(dtype)
    cos_sin = cache.index_select(0, positions)
    half = cos_sin.shape[-1] // 2
    # [T, 2, half] -> [T, 2, 2*half]: each half is duplicated in place.
    expanded = cos_sin.view(-1, 2, half).repeat(1, 1, 2)
    cos, sin = expanded.chunk(2, dim=1)
    # The kernel rejects strided cos/sin inputs; the chunk above is a view.
    cos = cos.reshape(1, -1, 1, expanded.shape[-1]).contiguous()
    sin = sin.reshape(1, -1, 1, expanded.shape[-1]).contiguous()
    return cos, sin


def _forward_oot_with_cache_fallback(
    self,
    positions: torch.Tensor,
    query: torch.Tensor,
    key: torch.Tensor | None,
    offsets: torch.Tensor | None = None,
    is_neox_style_override: bool | None = None,
    out_dtype: torch.dtype | None = None,
):
    from vllm_ascend.ops.rotary_embedding import get_cos_and_sin_slice

    cos, sin = get_cos_and_sin_slice()
    if cos is not None and sin is not None:
        return _ORIGINAL_FORWARD_OOT(
            self,
            positions,
            query,
            key,
            offsets=offsets,
            is_neox_style_override=is_neox_style_override,
            out_dtype=out_dtype,
        )

    if out_dtype is not None:
        raise NotImplementedError(f"Unsupported RoPE output dtype on 310P: {out_dtype}")
    if offsets is not None:
        raise NotImplementedError("Batched rotary embedding is currently not supported on NPU.")
    if key is None:
        raise NotImplementedError("MiniCPM-o 4.5 310P RoPE requires a key tensor")

    is_neox_style = self.is_neox_style
    if is_neox_style_override is not None:
        is_neox_style = is_neox_style_override
    rotary_mode = "half" if is_neox_style else "interleave"

    num_tokens = query.shape[0]
    if self.head_size in (64, 128) and self.rotary_dim == self.head_size:
        # The fused op covers the full-head K=64/128 shape used by the text
        # and talker stacks; keep the shared-slice code path's exact layout.
        import torch_npu

        query_shape, key_shape = query.shape, key.shape
        cos, sin = _cos_sin_from_cache(self.cos_sin_cache, positions, query.dtype)
        query = query.contiguous().view(1, num_tokens, -1, self.head_size)
        key = key.contiguous().view(1, num_tokens, -1, self.head_size)
        query, key = torch_npu.npu_apply_rotary_pos_emb(query, key, cos, sin, rotary_mode=rotary_mode)
        return query.view(query_shape), key.view(key_shape)

    # Partial rotary or an unsupported head size: use the portable op that
    # builds cos/sin from ``cos_sin_cache`` itself.
    from vllm_ascend.ops.rotary_embedding import rope_forward_oot

    query_shape, key_shape = query.shape, key.shape
    query, key = rope_forward_oot(
        positions,
        query,
        key,
        self.cos_sin_cache,
        self.head_size,
        self.rotary_dim,
        is_neox_style,
    )
    return query.view(query_shape), key.view(key_shape)


def apply_minicpmo_4_5_patches() -> None:
    """Install the MiniCPM-o 4.5 310P patches."""
    global _PATCHED, _ORIGINAL_FORWARD_OOT

    if _PATCHED:
        return

    from vllm_ascend._310p.ops.rotary_embedding import AscendRotaryEmbedding310

    _ORIGINAL_FORWARD_OOT = AscendRotaryEmbedding310.forward_oot
    AscendRotaryEmbedding310.forward_oot = _forward_oot_with_cache_fallback  # type: ignore[method-assign]

    # The vision tower, resampler, audio encoder, CFM DiT and Code2Wav all call
    # torch SDPA, whose 310P kernel fails outright. This is process-wide and
    # therefore covers every stage that loads a MiniCPM-o model.
    from vllm_omni.platforms.npu._310p.patch.attention import apply_attention_patches

    apply_attention_patches()

    _PATCHED = True
    logger.info("MiniCPM-o 4.5 310P patch: RoPE derives cos/sin from the layer cache for VL models")
    logger.info("MiniCPM-o 4.5 310P patch: SDPA routed through npu_prompt_flash_attention")
