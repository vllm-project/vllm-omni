# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Streaming Realization forward using official TP modules and paged causal attention."""

from __future__ import annotations

from collections.abc import Mapping

import torch
import torch.nn.functional as F

from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import MiniMaxH3DiTModel

from .contracts import RealizationSequence, dense_mask
from .kernels import gated_residual, modulate


def rms(module, value):
    return F.rms_norm(value, (value.shape[-1],), module.weight, module.variance_epsilon)


def rotary(value, frequencies, coefficients=None):
    w = frequencies.shape[-1]
    rotated, tail = value[..., :w], value[..., w:]
    cos, sin = (
        (frequencies.cos().to(value.dtype)[:, None], frequencies.sin().to(value.dtype)[:, None])
        if coefficients is None
        else coefficients
    )
    if value.device.type == "cuda" and value.dtype in (torch.bfloat16, torch.float16):
        from .kernels import rotary_cuda

        return rotary_cuda(value, (cos, sin))
    a, b = rotated.chunk(2, dim=-1)
    return torch.cat((rotated * cos + torch.cat((-b, a), -1) * sin, tail), -1).contiguous()


def refiner_mask(s: RealizationSequence) -> torch.Tensor:
    mask = dense_mask(s.refiner_groups, s.refiner_groups, s.device, refiner=True)
    if s.text_valid_rows is not None or s.shared_valid_rows is not None:
        shared = sum(g.end - g.start for g in s.refiner_groups if g.kind == "shared")
        keys = torch.arange(mask.shape[1], device=s.device)
        if s.shared_valid_rows is not None:
            mask = mask & ((keys < s.shared_valid_rows[0]) | (keys >= shared))[None, :]
        if s.text_valid_rows is not None:
            mask = mask & (keys < shared + s.text_valid_rows[0])[None, :]
    return mask


def split_qkv(module, packed):
    nh, nkv, hd = module.num_heads, module.num_kv_heads, module.head_dim
    q, k, v = packed.split([nh * hd, nkv * hd, nkv * hd], dim=-1)
    return rms(module.q_norm, q.view(-1, nh, hd)), rms(module.k_norm, k.view(-1, nkv, hd)), v.view(-1, nkv, hd)


def attention(module, hidden, mask, frequencies=None, paged=None, rotary_coefficients=None):
    q, k, v = split_qkv(module, module.qkv_proj(hidden)[0])
    if frequencies is not None:
        q, k = rotary(q, frequencies, rotary_coefficients), rotary(k, frequencies, rotary_coefficients)
    if paged is not None:
        plan, pool, layer, tx = paged
        out = plan.forward(q, k, v, pool, layer, module.softmax_scale)
        if tx is not None:
            pool.write_layer(tx, layer, k, v)
        return module.out_proj(out.flatten(1).to(hidden.dtype))[0], None
    if mask is not None:
        vk = mask.any(dim=0)[:, None, None]
        k, v = torch.where(vk, k, k.new_zeros(())), torch.where(vk, v, v.new_zeros(()))
    if q.shape[1] != k.shape[1]:
        rep = q.shape[1] // k.shape[1]
        k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
    out = F.scaled_dot_product_attention(
        q.transpose(0, 1)[None],
        k.transpose(0, 1)[None],
        v.transpose(0, 1)[None],
        attn_mask=mask,
        dropout_p=0.0,
        is_causal=False,
        scale=module.softmax_scale,
    )
    return module.out_proj(out[0].transpose(0, 1).flatten(1).to(hidden.dtype))[0], None


def refine_text(model, s: RealizationSequence, *, mask_fn=refiner_mask) -> torch.Tensor:
    text, _ = model.condition_proj(s.refiner_text[0].to(model.condition_proj.weight.dtype))
    if text.shape[0]:
        rm = mask_fn(s)
        for blk in model.token_refiner.blocks:
            text = text + attention(blk.attn, rms(blk.norm1, text), rm)[0]
            text = text + blk.mlp(rms(blk.norm2, text))
        text = rms(model.token_refiner.final_norm, text)
    return text[s.text_selection]


def embed_sequence(model, s, *, validate=False, mask_fn=refiner_mask, refined_text=None):
    sel = refine_text(model, s, mask_fn=mask_fn) if refined_text is None else refined_text
    hidden = sel.new_zeros((s.length, model.hidden_size))
    hidden.index_copy_(0, s.text_indices, sel.to(hidden.dtype))
    for idx, src, proj in (
        (s.video_indices, s.video[0], model.video_patch_proj),
        (s.audio_indices, s.audio[0], model.audio_patch_proj),
    ):
        hidden.index_copy_(0, idx, proj(src.to(proj.weight.dtype))[0].to(hidden.dtype))
    if model.role_embedding_enabled:
        if validate and (s.roles > 1).any():
            raise ValueError("Invalid Realization role embedding ID")
        hidden = hidden + model.role_embeddings(s.roles.clamp_min(0)).to(hidden.dtype) * (s.roles >= 0)[:, None]
    return hidden


class _NoDefaultAdalnOffload:
    def __init__(self, wrapped):
        self._wrapped, self.minimax_h3_adaln_offload = wrapped, False

    def __getattr__(self, name):
        return getattr(self._wrapped, name)


class DuoTransformer(MiniMaxH3DiTModel):
    """Official BF16 causal-base Realization architecture with frame-v5 streaming cache."""

    _sp_plan: dict[str, object] = {}

    def __init__(self, od_config, quant_config=None):
        pc = od_config.parallel_config
        if pc.tensor_parallel_size not in (1, 2, 4, 8) or pc.sequence_parallel_size not in (None, 1):
            raise ValueError("Duo requires TP1/2/4/8 and SP1; AR context is not CP sharded")
        if quant_config is not None:
            raise ValueError("Duo causal-base requires BF16 Realization weights")
        cc, has_cc, patched = getattr(od_config, "cache_config", None), hasattr(od_config, "cache_config"), False
        if isinstance(cc, Mapping) and "minimax_h3_adaln_offload" not in cc:
            od_config.cache_config, patched = {**cc, "minimax_h3_adaln_offload": False}, True
        elif not isinstance(cc, Mapping) and (cc is None or not hasattr(cc, "minimax_h3_adaln_offload")):
            od_config.cache_config, patched = (
                ({"minimax_h3_adaln_offload": False} if cc is None else _NoDefaultAdalnOffload(cc)),
                True,
            )
        try:
            super().__init__(od_config, diffusers_weights=False)
        finally:
            if patched:
                if has_cc:
                    od_config.cache_config = cc
                else:
                    delattr(od_config, "cache_config")
        self.quant_config = None
        if (
            self.arch.num_attention_heads % pc.tensor_parallel_size
            or self.arch.ffn_hidden_size % pc.tensor_parallel_size
        ):
            raise ValueError("Realization heads/FFN must divide evenly across TP ranks")
        explicit_mb = (
            "minimax_h3_adaln_cache_mb" in cc if isinstance(cc, Mapping) else hasattr(cc, "minimax_h3_adaln_cache_mb")
        )
        self._configure_adaln_cache(
            (getattr(od_config, "model_config", None) or {}).get("duo", {}), explicit_mb=explicit_mb
        )
        self.role_embeddings = torch.nn.Embedding(2, self.hidden_size, dtype=torch.float32)
        torch.nn.init.zeros_(self.role_embeddings.weight)
        self.role_embedding_enabled = self._realization_base_loaded = self._realization_adapter_loaded = False
        self._realization_weight_generation = 0

    def _configure_adaln_cache(self, duo_opts, *, explicit_mb: bool = False) -> None:
        if (cache := getattr(self, "adaln_cache", None)) is None:
            return
        if cache.offload_weights or cache.online_checkpoint:
            raise ValueError("Duo resident Realization does not support H3 AdaLN offload/online checkpoint mode")
        if type(enabled := duo_opts.get("adaln_cache", True)) is not bool:
            raise ValueError("Duo adaln_cache option must be boolean")
        if "adaln_cache_mb" in duo_opts:
            if type(mb := duo_opts["adaln_cache_mb"]) is not int or mb < 0:
                raise ValueError("Duo adaln_cache_mb must be a nonnegative integer")
            cache.max_bytes = mb * 1024**2
        elif enabled and cache.max_bytes > 0 and not explicit_mb:
            cache.max_bytes = 1024 * 1024**2  # 50+1 causal-base needs ~989 MiB -> 100% warm hits.
        if not enabled or cache.max_bytes == 0:
            cache.max_bytes = 0
            cache.clear()

    def invalidate_adaln_cache(self) -> None:
        self._realization_weight_generation += 1
        if (cache := getattr(self, "adaln_cache", None)) is not None:
            cache.clear()

    def load_weights(self, weights):
        from .checkpoint import load_original_stream

        self.invalidate_adaln_cache()
        loaded = load_original_stream(self, weights)
        self.invalidate_adaln_cache()
        return loaded

    def _reset_adaln_prepare(self) -> None:
        if (cache := getattr(self, "adaln_cache", None)) is not None:
            cache._key = cache._input = None

    def _prepare_adaln_cache(self, times: torch.Tensor, temb: torch.Tensor) -> bool:
        if (cache := getattr(self, "adaln_cache", None)) is None:
            return False
        self._reset_adaln_prepare()
        capturing = times.device.type == "cuda" and torch.cuda.is_current_stream_capturing()
        if (
            not getattr(cache, "max_bytes", 0)
            or self.training
            or torch.is_grad_enabled()
            or torch.compiler.is_compiling()
            or capturing
        ):
            return False
        if (base_key := self._adaln_cache_key(times, temb)) is None:
            return False
        cache.prepare(temb, key=("duo_adaln_v1", self._realization_weight_generation, base_key))
        return cache._key is not None

    def prepare_block_cache(
        self, sequence: RealizationSequence
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Precompute step-invariant refined text and RoPE cos/sin once per block."""
        refined, freqs = refine_text(self, sequence), self.rope(sequence.positions[None])
        return refined, freqs, (freqs.cos().to(refined.dtype)[:, None], freqs.sin().to(refined.dtype)[:, None])

    def forward(
        self,
        sequence: RealizationSequence,
        times: torch.Tensor,
        *,
        cache=None,
        commit=False,
        paged_runtime,
        validate=True,
        conditioning=None,
        block_cache=None,
    ):
        if not self._realization_base_loaded:
            raise RuntimeError("Realization forward requires complete strict base load")
        s = sequence
        if validate:
            s.validate()
            if (
                times.ndim != 1
                or times.device != s.device
                or not torch.isfinite(times).all()
                or (s.time_ids >= times.numel()).any()
            ):
                raise ValueError("Realization times must be finite vector covering time_ids on sequence device")
            bad_c = (
                torch.is_grad_enabled()
                or any(g.kind == "noisy" for g in s.groups)
                or not torch.all(times == 1)
                or torch.any(s.time_ids != 0)
            )
            if commit and bad_c:
                raise ValueError("Realization commit requires no_grad, clean groups, t=1 and time_ids=0")
        if block_cache is not None:
            refined_text, freqs, rot = block_cache
            hidden = embed_sequence(self, s, validate=validate, refined_text=refined_text)
        else:
            hidden, freqs = embed_sequence(self, s, validate=validate), self.rope(s.positions[None])
            rot = (freqs.cos().to(hidden.dtype)[:, None], freqs.sin().to(hidden.dtype)[:, None])
        temb = self.time_embedder(times) if conditioning is None else None
        indices = s.time_ids * 3 + s.tags
        if conditioning is None and temb is not None:
            self._prepare_adaln_cache(times, temb)
        else:
            self._reset_adaln_prepare()
        try:
            for i, blk in enumerate(self.blocks):
                shift, scale, gate, ff_shift, ff_scale, ff_gate = (
                    blk.adaln_proj(temb) if conditioning is None else conditioning[i]
                )
                out, _ = attention(
                    blk.attn,
                    modulate(rms(blk.norm1, hidden), scale, shift, indices),
                    None,
                    freqs,
                    (*paged_runtime[:2], i, paged_runtime[2]),
                    rot,
                )
                hidden = gated_residual(hidden, gate, out, indices)
                hidden = gated_residual(
                    hidden, ff_gate, blk.mlp(modulate(rms(blk.norm2, hidden), ff_scale, ff_shift, indices)), indices
                )
            if commit:
                return (s.video, s.audio), paged_runtime[2].candidate
            shift, scale = self.final_layer.adaln_proj(temb) if conditioning is None else conditioning[-1]
            hidden = modulate(rms(self.final_layer.norm, hidden), scale, shift, s.time_ids)
            video, _ = self.final_layer.video_out(hidden[s.video_indices].to(self.final_layer.video_out.weight.dtype))
            audio, _ = self.final_layer.audio_out(hidden[s.audio_indices].to(self.final_layer.audio_out.weight.dtype))
            return (video[None], audio[None]), cache
        finally:
            self._reset_adaln_prepare()
