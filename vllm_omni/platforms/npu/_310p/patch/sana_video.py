# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Patch SANA-Video components for the Ascend 310P NPU path.

Ascend 310P (Atlas 300I Duo) requires five targeted adjustments to run
``SanaVideoPipeline`` / ``SanaVideoI2VPipeline`` accurately on-device:

1. ``SanaLinearAttention``: use dual-operand per-slice L2 normalization around
   Cube matmuls (310P silently casts FP32 Cube inputs to FP16 ``[-65504, 65504]``
   before FP32 accumulation), keep the denominator in FP32, and replace inplace
   strided RoPE writes with ``torch.stack(...).flatten(-2)``.
2. ``GLUMBTempConv``: materialize zero-``storage_offset`` tensors before
   ``nonlinearity`` on the second half of ``torch.chunk(hidden_states, 2, dim=1)``.
3. ``WanRotaryPosEmbed``: cast ``float64`` RoPE buffers to ``float32`` and
   return contiguous zero-offset tensors.
4. ``Gemma-2`` text encoder: run in FP32 on CPU (avoiding 310P NPU FP32
   divergence of ~149% rel L2 and saving ~10 GB VRAM) while returning embeddings
   in the transformer runtime dtype and device.
5. ``AutoencoderKLWan`` upsampling: rewrite ``nearest-exact`` to ``nearest``
   (equivalent for integer scale factors; avoids 310P internal-format errors).
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import torch
from vllm.logger import init_logger

if TYPE_CHECKING:
    from torch import nn

    from vllm_omni.diffusion.data import OmniDiffusionConfig

logger = init_logger(__name__)

_LINEAR_ATTN_PATCHED = False
_NORM_TARGET = 16.0
_NORM_SCALE_DIV = _NORM_TARGET * _NORM_TARGET
_NORM_EPS = 1e-12


def _ensure_zero_offset(tensor: torch.Tensor) -> torch.Tensor:
    """Return a contiguous tensor with ``storage_offset() == 0``."""
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    if tensor.storage_offset() != 0:
        tensor = tensor.clone()
    return tensor


def row_l2_matmul_310p(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Dual-operand per-slice L2 normalized matmul avoiding 310P FP16 Cube clamping.

    On Ascend 310P, Cube matmul units cast FP32 inputs to FP16 before FP32
    accumulation, clamping any entry with ``|x| > 65504``. Scaling each row of
    ``a`` and each column of ``b`` by its L2 norm via ``vector_norm`` (avoiding
    310P ``ReduceMax`` bugs) brings both operands into ``[-16, 16]``.
    """
    a_clean = _ensure_zero_offset(a)
    b_clean = _ensure_zero_offset(b)
    s_a = torch.linalg.vector_norm(a_clean, ord=2, dim=-1, keepdim=True).clamp_min(_NORM_EPS)
    s_b = torch.linalg.vector_norm(b_clean, ord=2, dim=-2, keepdim=True).clamp_min(_NORM_EPS)
    a_scaled = (a_clean / s_a) * _NORM_TARGET
    b_scaled = (b_clean / s_b) * _NORM_TARGET
    return torch.matmul(a_scaled, b_scaled) * ((s_a * s_b) / _NORM_SCALE_DIV)


def _apply_rotary_emb_310p(
    hidden_states: torch.Tensor,
    freqs_cos: torch.Tensor,
    freqs_sin: torch.Tensor,
) -> torch.Tensor:
    """Zero-inplace RoPE avoiding 310P ``as_strided`` slice-write corruption."""
    x1, x2 = hidden_states.unflatten(-1, (-1, 2)).unbind(-1)
    cos = freqs_cos[..., 0::2].contiguous()
    sin = freqs_sin[..., 1::2].contiguous()
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)
    return out.type_as(hidden_states).contiguous()


def apply_linear_attention_patch() -> None:
    """Idempotently patch ``SanaLinearAttention.forward`` for Ascend 310P."""
    global _LINEAR_ATTN_PATCHED

    from vllm_omni.diffusion.models.sana_video import transformer_sana_video as tsv

    attn_cls = tsv.SanaLinearAttention
    if _LINEAR_ATTN_PATCHED and getattr(attn_cls.forward, "_310p_sana_patched", False):
        return

    def _linear_attn_forward_310p(
        self,
        hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if rotary_emb is None:
            raise ValueError("SanaLinearAttention requires rotary_emb.")

        original_dtype = hidden_states.dtype
        query = self.to_q(hidden_states)
        key = self.to_k(hidden_states)
        value = self.to_v(hidden_states)

        if self.norm_q is not None:
            query = self.norm_q(query)
        if self.norm_k is not None:
            key = self.norm_k(key)

        query = query.unflatten(2, (self.heads, -1))
        key = key.unflatten(2, (self.heads, -1))
        value = value.unflatten(2, (self.heads, -1))

        query = torch.relu(query)
        key = torch.relu(key)

        query_rotate = _apply_rotary_emb_310p(query, *rotary_emb)
        key_rotate = _apply_rotary_emb_310p(key, *rotary_emb)

        # B, H, C, N
        query = query.permute(0, 2, 3, 1).float()
        key = key.permute(0, 2, 3, 1).float()
        query_rotate = query_rotate.permute(0, 2, 3, 1).float()
        key_rotate = key_rotate.permute(0, 2, 3, 1).float()
        value = value.permute(0, 2, 3, 1).float()

        k_sum = key.sum(dim=-1, keepdim=True)
        scores = row_l2_matmul_310p(value, key_rotate.transpose(-1, -2))
        if tsv.get_sequence_parallel_world_size() > 1:
            packed = torch.cat([scores, k_sum], dim=-1)
            packed = tsv.get_sp_group().all_reduce(packed)
            scores, k_sum = packed[..., :-1], packed[..., -1:]
        denom = row_l2_matmul_310p(k_sum.transpose(-2, -1), query)
        z = 1.0 / (denom + 1e-15)
        hidden_states = row_l2_matmul_310p(scores, query_rotate) * z

        hidden_states = hidden_states.flatten(1, 2).transpose(1, 2).to(original_dtype)
        hidden_states = self.to_out[0](hidden_states)
        hidden_states = self.to_out[1](hidden_states)
        return hidden_states

    _linear_attn_forward_310p._310p_sana_patched = True  # type: ignore[attr-defined]
    attn_cls.forward = _linear_attn_forward_310p
    _LINEAR_ATTN_PATCHED = True
    logger.info("310P: patched SanaLinearAttention with zero-inplace RoPE and Cube-safe row_l2 matmul.")


def apply_glumb_conv_patch(model: nn.Module) -> None:
    """Ensure ``GLUMBTempConv`` gate slices have ``storage_offset == 0``."""
    transformer = getattr(model, "transformer", None)
    if transformer is None:
        return

    wrapped = 0
    for mod in transformer.modules():
        if type(mod).__name__ != "GLUMBTempConv":
            continue
        if getattr(mod, "_310p_glumb_patched", False):
            continue
        nonlinearity = getattr(mod, "nonlinearity", None)
        if nonlinearity is None:
            continue

        def _zero_offset_pre_hook(_m, args):
            return tuple(_ensure_zero_offset(a) if isinstance(a, torch.Tensor) else a for a in args)

        nonlinearity.register_forward_pre_hook(_zero_offset_pre_hook)
        mod._310p_glumb_patched = True  # type: ignore[attr-defined]
        wrapped += 1

    if wrapped:
        logger.info("310P: installed zero-offset pre-hook on %d GLUMBTempConv modules.", wrapped)


def apply_rotary_pos_embed_patch(model: nn.Module) -> None:
    """Cast ``WanRotaryPosEmbed`` FP64 buffers to FP32 and ensure contiguous outputs."""
    transformer = getattr(model, "transformer", None)
    if transformer is None:
        return

    for mod in transformer.modules():
        if type(mod).__name__ != "WanRotaryPosEmbed":
            continue
        if getattr(mod, "_310p_rope_patched", False):
            continue
        for buf_name in ("freqs_cos", "freqs_sin"):
            buf = getattr(mod, buf_name, None)
            if isinstance(buf, torch.Tensor) and buf.dtype == torch.float64:
                mod.register_buffer(buf_name, buf.to(torch.float32), persistent=False)

        orig_forward = mod.forward

        @functools.wraps(orig_forward)
        def _rope_forward_310p(*args, _orig=orig_forward, **kwargs):
            res = _orig(*args, **kwargs)
            if isinstance(res, tuple):
                return tuple(_ensure_zero_offset(t) if isinstance(t, torch.Tensor) else t for t in res)
            return res

        mod.forward = _rope_forward_310p
        mod._310p_rope_patched = True  # type: ignore[attr-defined]
        logger.info("310P: patched WanRotaryPosEmbed buffers to float32 and contiguous outputs.")


def _get_transformer_dtype(model: nn.Module, fallback: torch.dtype | None) -> torch.dtype | None:
    transformer = getattr(model, "transformer", None)
    if transformer is None:
        return fallback
    direct = getattr(transformer, "dtype", None)
    if isinstance(direct, torch.dtype):
        return direct
    params_fn = getattr(transformer, "parameters", None)
    if callable(params_fn):
        for param in params_fn():
            return param.dtype
    return fallback


def apply_text_encoder_cpu_patch(model: nn.Module, od_config: OmniDiffusionConfig) -> None:
    """Keep Gemma-2 text encoder on CPU in FP32 and cast embeds to transformer dtype."""
    text_encoder = getattr(model, "text_encoder", None)
    if text_encoder is None or getattr(model, "_310p_text_encoder_cpu_patched", False):
        return

    cpu_device = torch.device("cpu")
    for param in text_encoder.parameters():
        if param.is_floating_point() and (param.dtype != torch.float32 or param.device.type != "cpu"):
            param.data = param.data.to(device=cpu_device, dtype=torch.float32)
    for buf in text_encoder.buffers():
        if buf.device.type != "cpu":
            buf.data = buf.data.to(device=cpu_device)
        elif buf.is_floating_point() and buf.dtype != torch.float32:
            buf.data = buf.data.to(dtype=torch.float32)

    orig_get_embeds = getattr(model, "_get_gemma_prompt_embeds", None)
    if callable(orig_get_embeds):

        @functools.wraps(orig_get_embeds)
        def _get_gemma_prompt_embeds_cpu(
            prompt,
            device: torch.device,
            dtype: torch.dtype,
            clean_caption: bool = False,
            max_sequence_length: int = 300,
            complex_human_instruction: list[str] | None = None,
        ):
            target_dtype = _get_transformer_dtype(model, getattr(od_config, "dtype", dtype)) or dtype
            embeds, mask = orig_get_embeds(
                prompt=prompt,
                device=cpu_device,
                dtype=torch.float32,
                clean_caption=clean_caption,
                max_sequence_length=max_sequence_length,
                complex_human_instruction=complex_human_instruction,
            )
            return embeds.to(device=device, dtype=target_dtype), mask.to(device=device)

        model._get_gemma_prompt_embeds = _get_gemma_prompt_embeds_cpu

    model._310p_text_encoder_cpu_patched = True  # type: ignore[attr-defined]
    logger.info("310P: moved SANA Gemma-2 text encoder to CPU FP32 to avoid NPU divergence.")


def apply_wan_vae_upsample_patch(model: nn.Module) -> None:
    """Rewrite ``nearest-exact`` upsampling in ``AutoencoderKLWan`` to ``nearest``."""
    vae = getattr(model, "vae", None)
    if vae is None:
        return

    updated = 0
    for mod in vae.modules():
        if getattr(mod, "mode", None) == "nearest-exact":
            mod.mode = "nearest"
            updated += 1

    if updated:
        logger.info("310P: rewrote %d Wan VAE upsample layers from nearest-exact to nearest.", updated)


def apply_sana_video_patches(model: nn.Module, od_config: OmniDiffusionConfig) -> None:
    """Apply all Ascend 310P stabilization patches for SANA-Video pipelines."""
    apply_linear_attention_patch()
    apply_glumb_conv_patch(model)
    apply_rotary_pos_embed_patch(model)
    apply_text_encoder_cpu_patch(model, od_config)
    apply_wan_vae_upsample_patch(model)
