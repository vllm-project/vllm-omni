# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Qwen3.5 hybrid GDN + Full-Attention tower for ACE-Music-V1-Flash DiT & text encoders.

Supports:
  - Causal text towers (prompt_encoder, lyrics_encoder)
  - Bidirectional DiT backbone with alternating GDN scan direction + layers 18-23
    learned Refiner cross-attention buffers
  - Zero-recomputation Refiner forward (``fast_refiner=True``) eliminating the
    duplicate ``in_proj_qkv + causal_conv1d`` (GDN) and ``q_proj + q_norm + RoPE``
    (attention) passes present in the upstream reference implementation.
  - Automatic fast GDN/conv1d/attention kernel selection: ``fla`` + ``causal_conv1d``
    + ``flash_attn``, falling back seamlessly to vLLM's built-in Triton FLA/Mamba
    kernels and PyTorch SDPA.
"""

from __future__ import annotations

import importlib
from importlib.util import find_spec
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from transformers import Qwen3_5TextConfig
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen
from vllm.logger import init_logger

logger = init_logger(__name__)

_FLASH_ATTENTION: Any = None
_FLASH_ATTENTION_KNOWN: bool = False


def _resolve_flash_attention() -> Any:
    global _FLASH_ATTENTION, _FLASH_ATTENTION_KNOWN
    if not _FLASH_ATTENTION_KNOWN:
        _FLASH_ATTENTION_KNOWN = True
        if find_spec("flash_attn") is not None:
            _FLASH_ATTENTION = getattr(importlib.import_module("flash_attn"), "flash_attn_func", None)
    return _FLASH_ATTENTION


def _resolve_gdn_kernels(device: torch.device) -> tuple[Any, Any, str, str]:
    """Select fastest available ``(causal_conv1d_fn, chunk_gated_delta_rule, conv_name, gdn_name)``."""
    if device.type != "cuda":
        return None, qwen.torch_chunk_gated_delta_rule, "torch_conv1d", "torch_gdn"

    conv_fn = None
    conv_name = "fused_4tap_conv1d"
    if find_spec("causal_conv1d") is not None:
        try:
            from causal_conv1d import causal_conv1d_fn as _c1d

            conv_fn = _c1d
            conv_name = "causal_conv1d"
        except ImportError:
            pass

    gdn_fn = getattr(qwen, "chunk_gated_delta_rule", None)
    gdn_name = "transformers.chunk_gated_delta_rule" if gdn_fn is not None else ""
    if gdn_fn is None:
        try:
            from fla.ops.gated_delta_rule import chunk_gated_delta_rule as _fla_gdn

            gdn_fn = _fla_gdn
            gdn_name = "fla.chunk_gated_delta_rule"
        except ImportError:
            pass
    if gdn_fn is None:
        for mod_path in (
            "vllm.model_executor.layers.mamba.ops.fla.chunk",
            "vllm.model_executor.layers.fla.ops",
        ):
            try:
                mod = importlib.import_module(mod_path)
                fn = getattr(mod, "chunk_gated_delta_rule", None)
                if fn is not None:
                    gdn_fn = fn
                    gdn_name = f"{mod_path}.chunk_gated_delta_rule"
                    break
            except ImportError:
                pass
    if gdn_fn is None:
        gdn_fn = qwen.torch_chunk_gated_delta_rule
        gdn_name = "torch_gdn"

    # Also patch module-level symbols on transformers' modeling_qwen3_5 when missing so
    # non-refiner layers 0..17 benefit from the fused kernel too.
    if conv_fn is not None and getattr(qwen, "causal_conv1d_fn", None) is None:
        qwen.causal_conv1d_fn = conv_fn
    if gdn_fn is not qwen.torch_chunk_gated_delta_rule and getattr(qwen, "chunk_gated_delta_rule", None) is None:
        qwen.chunk_gated_delta_rule = gdn_fn

    return conv_fn, gdn_fn, conv_name, gdn_name


def _load_refiner_buffers(layers: nn.ModuleList, state: dict[str, Tensor], bidirectional: bool) -> bool:
    fields = {
        "refiner_key": ((16, 2048), torch.bfloat16),
        "refiner_value": ((16, 2048), torch.bfloat16),
        "refiner_scale": ((), torch.float32),
    }
    present = {key for key in state if key.rsplit(".", 1)[-1] in fields}
    if not present:
        if bidirectional:
            raise ValueError("ACE-Music-V1-Flash DiT checkpoint is missing refiner buffers on layers 18..23")
        return False
    expected = {f"layers.{i}.{name}" for i in range(18, 24) for name in fields}
    if not bidirectional or len(layers) != 24 or present != expected:
        raise ValueError("Expected refiner buffers only on DiT layers 18 through 23")
    for index in range(18, 24):
        for name, (shape, dtype) in fields.items():
            tensor = state[f"layers.{index}.{name}"]
            if tuple(tensor.shape) != shape or tensor.dtype != dtype or not torch.isfinite(tensor).all():
                raise ValueError(f"Invalid refiner buffer layers.{index}.{name}")
            layers[index].register_buffer(name, tensor)
    return True


def _refiner_attention(query: Tensor, keys: Tensor, values: Tensor, attention: str) -> Tensor:
    """Attend audio rows ``[B, H, S_audio, D]`` to 16 learned refiner rows ``[H, 16, D]``."""
    batch = query.shape[0]
    flash = _resolve_flash_attention() if attention == "flash_attention_2" else None
    if flash is not None:
        key_rows = keys.unsqueeze(0).expand(batch, -1, -1, -1).transpose(1, 2).contiguous()
        value_rows = values.unsqueeze(0).expand(batch, -1, -1, -1).transpose(1, 2).contiguous()
        attended = flash(query.transpose(1, 2).contiguous(), key_rows, value_rows)
        return attended.transpose(1, 2)
    return F.scaled_dot_product_attention(
        query.contiguous(),
        keys.unsqueeze(0).expand(batch, -1, -1, -1).contiguous(),
        values.unsqueeze(0).expand(batch, -1, -1, -1).contiguous(),
    )


def _make_linear(weight: Tensor, bias: Tensor | None = None) -> nn.Linear:
    lin = nn.Linear(weight.shape[1], weight.shape[0], bias=bias is not None, device=weight.device, dtype=weight.dtype)
    lin.weight = nn.Parameter(weight.contiguous(), requires_grad=False)
    if bias is not None:
        lin.bias = nn.Parameter(bias.contiguous(), requires_grad=False)
    return lin


class _FusedSiLUMLP(nn.Module):
    """Single gate_up GEMM + SwiGLU + down GEMM."""

    def __init__(self, mlp: nn.Module) -> None:
        super().__init__()
        w_gu = torch.cat((mlp.gate_proj.weight.data, mlp.up_proj.weight.data), dim=0)
        self.gate_up_proj = _make_linear(w_gu)
        self.down_proj = _make_linear(mlp.down_proj.weight.data)

    def forward(self, x: Tensor) -> Tensor:
        gu = self.gate_up_proj(x)
        gate, up = gu.chunk(2, dim=-1)
        return self.down_proj(F.silu(gate) * up)


class _FusedGDNLayer(nn.Module):
    """Fused Qwen3.5 GatedDeltaNet decoder layer (1 in_proj GEMM + 1 gate_up MLP GEMM + optional Refiner)."""

    def __init__(
        self,
        layer: nn.Module,
        conv_fn: Any,
        gdn_fn: Any,
        *,
        reverse_scan: bool,
        has_refiner: bool,
        attention: str,
    ) -> None:
        super().__init__()
        self.input_layernorm = layer.input_layernorm
        self.post_attention_layernorm = layer.post_attention_layernorm
        self.mlp = _FusedSiLUMLP(layer.mlp)
        self.conv_fn = conv_fn
        self.gdn_fn = gdn_fn
        self.reverse_scan = reverse_scan
        self.has_refiner = has_refiner
        self.attention = attention

        m = layer.linear_attn
        self.key_dim = int(m.key_dim)
        self.value_dim = int(m.value_dim)
        self.head_k_dim = int(m.head_k_dim)
        self.head_v_dim = int(m.head_v_dim)
        self.num_k_heads = int(m.num_k_heads)
        self.num_v_heads = int(m.num_v_heads)
        self.activation = m.activation
        self.conv1d = m.conv1d
        self.conv_kernel_size = int(m.conv1d.weight.shape[-1])
        self.register_buffer("conv_w_t", m.conv1d.weight.detach().squeeze(1).transpose(0, 1).float().contiguous())
        if m.conv1d.bias is not None:
            self.register_buffer("conv_bias_f32", m.conv1d.bias.detach().float().contiguous())
        else:
            self.conv_bias_f32 = None
        self.norm = m.norm
        self.register_buffer("neg_A_exp", (-m.A_log.float().exp()).contiguous())
        self.register_buffer("dt_bias", m.dt_bias.float().contiguous())

        w_qkvz = torch.cat((m.in_proj_qkv.weight.data, m.in_proj_z.weight.data), dim=0)
        self.in_proj_qkvz = _make_linear(w_qkvz)
        w_ba = torch.cat((m.in_proj_b.weight.data, m.in_proj_a.weight.data), dim=0)
        self.in_proj_ba = _make_linear(w_ba)
        self.out_proj = _make_linear(m.out_proj.weight.data)
        self.qkv_dim = self.key_dim * 2 + self.value_dim
        self.b_dim = int(m.in_proj_b.weight.shape[0])

        if has_refiner:
            self.register_buffer("refiner_key", layer.refiner_key)
            self.register_buffer("refiner_value", layer.refiner_value)
            self.register_buffer("refiner_scale", layer.refiner_scale)

    def forward(self, hidden: Tensor, positions: tuple[Tensor, Tensor], audio_start: int | None = None) -> Tensor:
        del positions
        normed = self.input_layernorm(hidden)
        scan = normed.flip(1) if self.reverse_scan else normed
        bsz, seq_len, _ = scan.shape

        qkvz = self.in_proj_qkvz(scan)
        x_qkv = qkvz[..., : self.qkv_dim]
        z = qkvz[..., self.qkv_dim :].reshape(bsz, seq_len, -1, self.head_v_dim)
        ba = self.in_proj_ba(scan)
        b, a = ba[..., : self.b_dim], ba[..., self.b_dim :]

        if self.conv_fn is not None:
            mixed_qkv = self.conv_fn(
                x_qkv.transpose(1, 2).contiguous(),
                self.conv1d.weight.squeeze(1),
                self.conv1d.bias,
                activation=self.activation,
            ).transpose(1, 2)
        else:
            # Zero-transpose [B, S, D] 4-tap causal depthwise conv + SiLU.
            # Under torch.compile this lowers to a single coalesced Triton pointwise kernel.
            k = self.conv_kernel_size
            x_pad = F.pad(x_qkv, (0, 0, k - 1, 0))
            acc = x_pad[:, 0:seq_len].float() * self.conv_w_t[0]
            for tap in range(1, k):
                acc = acc + x_pad[:, tap : seq_len + tap].float() * self.conv_w_t[tap]
            if self.conv_bias_f32 is not None:
                acc = acc + self.conv_bias_f32
            mixed_qkv = F.silu(acc).to(x_qkv.dtype)

        query, key, value = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        query = query.reshape(bsz, seq_len, self.num_k_heads, self.head_k_dim)
        key = key.reshape(bsz, seq_len, self.num_k_heads, self.head_k_dim)
        value = value.reshape(bsz, seq_len, self.num_v_heads, self.head_v_dim)

        beta = b.sigmoid()
        g = self.neg_A_exp * F.softplus(a.float() + self.dt_bias)

        if self.num_v_heads > self.num_k_heads:
            rep = self.num_v_heads // self.num_k_heads
            q_in = query.repeat_interleave(rep, dim=2)
            k_in = key.repeat_interleave(rep, dim=2)
        else:
            q_in, k_in = query, key

        core_out, _ = self.gdn_fn(
            q_in,
            k_in,
            value,
            g=g,
            beta=beta,
            initial_state=None,
            output_final_state=False,
            use_qk_l2norm_in_kernel=True,
        )
        core_out = self.norm(core_out.reshape(-1, self.head_v_dim), z.reshape(-1, self.head_v_dim))
        mixed = self.out_proj(core_out.reshape(bsz, seq_len, -1))

        if self.reverse_scan:
            mixed = mixed.flip(1)
            if self.has_refiner:
                query = query.flip(1)

        if self.has_refiner:
            assert audio_start is not None
            heads, width = query.shape[-2:]
            keys = self.refiner_key.unflatten(-1, (heads, width)).transpose(0, 1)
            values = self.refiner_value.unflatten(-1, (heads, width)).transpose(0, 1)
            audio_q = query[:, audio_start:].transpose(1, 2)
            update = _refiner_attention(audio_q, keys, values, self.attention)
            update = update.transpose(1, 2).flatten(2)
            audio = mixed[:, audio_start:] + (self.refiner_scale * update).to(mixed.dtype)
            residual = hidden + torch.cat((mixed[:, :audio_start], audio), dim=1)
        else:
            residual = hidden + mixed
        return residual + self.mlp(self.post_attention_layernorm(residual))


class _FusedAttnLayer(nn.Module):
    """Fused Qwen3.5 Full-Attention decoder layer (1 QKV GEMM + 1 gate_up MLP GEMM + optional Refiner)."""

    def __init__(
        self,
        layer: nn.Module,
        *,
        is_causal: bool,
        has_refiner: bool,
        attention: str,
    ) -> None:
        super().__init__()
        self.input_layernorm = layer.input_layernorm
        self.post_attention_layernorm = layer.post_attention_layernorm
        self.mlp = _FusedSiLUMLP(layer.mlp)
        self.is_causal = is_causal
        self.has_refiner = has_refiner
        self.attention = attention

        m = layer.self_attn
        self.head_dim = int(m.head_dim)
        self.scaling = float(m.scaling)
        self.q_norm = m.q_norm
        self.k_norm = m.k_norm
        self.q_dim = int(m.q_proj.weight.shape[0])
        self.k_dim = int(m.k_proj.weight.shape[0])
        self.v_dim = int(m.v_proj.weight.shape[0])
        w_qkv = torch.cat((m.q_proj.weight.data, m.k_proj.weight.data, m.v_proj.weight.data), dim=0)
        self.qkv_proj = _make_linear(w_qkv)
        self.o_proj = _make_linear(m.o_proj.weight.data)

        if has_refiner:
            self.register_buffer("refiner_key", layer.refiner_key)
            self.register_buffer("refiner_value", layer.refiner_value)
            self.register_buffer("refiner_scale", layer.refiner_scale)

    def forward(self, hidden: Tensor, positions: tuple[Tensor, Tensor], audio_start: int | None = None) -> Tensor:
        normed = self.input_layernorm(hidden)
        input_shape = normed.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)

        qkv = self.qkv_proj(normed)
        q_raw, k_raw, v_raw = torch.split(qkv, [self.q_dim, self.k_dim, self.v_dim], dim=-1)
        query_states, gate = torch.chunk(q_raw.view(*input_shape, -1, self.head_dim * 2), 2, dim=-1)
        gate = gate.reshape(*input_shape, -1)

        query_states = self.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(k_raw.view(hidden_shape)).transpose(1, 2)
        value_states = v_raw.view(hidden_shape).transpose(1, 2)

        cos, sin = positions
        query_states, key_states = qwen.apply_rotary_pos_emb(query_states, key_states, cos, sin)

        flash = _resolve_flash_attention() if self.attention == "flash_attention_2" else None
        if flash is not None:
            attn_out = flash(
                query_states.transpose(1, 2),
                key_states.transpose(1, 2),
                value_states.transpose(1, 2),
                causal=self.is_causal,
                softmax_scale=self.scaling,
            )
        else:
            num_kv_groups = query_states.shape[1] // key_states.shape[1]
            attn_out = F.scaled_dot_product_attention(
                query_states,
                key_states,
                value_states,
                is_causal=self.is_causal,
                scale=self.scaling,
                enable_gqa=num_kv_groups > 1,
            ).transpose(1, 2)

        attn_out = attn_out.reshape(*input_shape, -1).contiguous() * torch.sigmoid(gate)
        mixed = self.o_proj(attn_out)

        if self.has_refiner:
            assert audio_start is not None
            query = query_states.transpose(1, 2)
            heads, width = query.shape[-2:]
            keys = self.refiner_key.unflatten(-1, (heads, width)).transpose(0, 1)
            values = self.refiner_value.unflatten(-1, (heads, width)).transpose(0, 1)
            audio_q = query[:, audio_start:].transpose(1, 2)
            update = _refiner_attention(audio_q, keys, values, self.attention)
            update = update.transpose(1, 2).flatten(2)
            audio = mixed[:, audio_start:] + (self.refiner_scale * update).to(mixed.dtype)
            residual = hidden + torch.cat((mixed[:, :audio_start], audio), dim=1)
        else:
            residual = hidden + mixed
        return residual + self.mlp(self.post_attention_layernorm(residual))


class AceQwen35Tower(nn.Module):
    """Qwen3.5 decoder stack for ACE-Music-V1-Flash text encoders and bidirectional DiT."""

    def __init__(
        self,
        spec: dict[str, Any],
        state: dict[str, Tensor],
        norm: Tensor,
        device: torch.device,
        *,
        bidirectional: bool,
        fuse_projections: bool = False,
    ) -> None:
        super().__init__()
        self.conv_fn, self.gdn_fn, self.conv_backend, self.gdn_backend = _resolve_gdn_kernels(device)
        attention = (
            "flash_attention_2" if (device.type == "cuda" and _resolve_flash_attention() is not None) else "sdpa"
        )
        config = Qwen3_5TextConfig.from_dict(dict(spec), attn_implementation=attention)
        self.attention = getattr(config, "_attn_implementation", attention)
        self.bidirectional = bidirectional
        self.fuse_projections = bool(fuse_projections or bidirectional)

        with torch.device("meta"):
            self.layers = nn.ModuleList(
                qwen.Qwen3_5DecoderLayer(config, index) for index in range(config.num_hidden_layers)
            )
            self.norm = qwen.Qwen3_5RMSNorm(config.hidden_size, config.rms_norm_eps)
            for layer in self.layers:
                if hasattr(layer, "self_attn"):
                    layer.self_attn.is_causal = not bidirectional
                else:
                    gdn = layer.linear_attn
                    if hasattr(gdn, "chunk_gated_delta_rule"):
                        gdn.causal_conv1d_fn = self.conv_fn
                        gdn.chunk_gated_delta_rule = self.gdn_fn
                    gdn.norm = qwen.Qwen3_5RMSNormGated(gdn.head_v_dim, eps=config.rms_norm_eps)

        self.has_refiner = _load_refiner_buffers(self.layers, state, bidirectional)
        self.load_state_dict({**state, "norm.weight": norm}, assign=True, strict=True)
        with torch.device(device):
            self.rotary = qwen.Qwen3_5TextRotaryEmbedding(config)

        if self.fuse_projections:
            fused: list[nn.Module] = []
            for index, layer in enumerate(self.layers):
                has_ref = self.has_refiner and index >= 18
                if hasattr(layer, "self_attn"):
                    fused.append(
                        _FusedAttnLayer(
                            layer,
                            is_causal=not bidirectional,
                            has_refiner=has_ref,
                            attention=self.attention,
                        )
                    )
                else:
                    fused.append(
                        _FusedGDNLayer(
                            layer,
                            self.conv_fn,
                            self.gdn_fn,
                            reverse_scan=bool(bidirectional and index % 2),
                            has_refiner=has_ref,
                            attention=self.attention,
                        )
                    )
            self.layers = nn.ModuleList(fused)

        self.requires_grad_(False)
        self.eval()

    def positions(self, length: int, dtype: torch.dtype) -> tuple[Tensor, Tensor]:
        device = self.rotary.inv_freq.device
        ids = torch.arange(length, device=device)[None, :]
        return self.rotary(torch.empty(0, device=device, dtype=dtype), ids)

    def forward(
        self,
        hidden: Tensor,
        positions: tuple[Tensor, Tensor],
        mask: Tensor | None = None,
        reverse: Tensor | None = None,
        audio_start: int | None = None,
    ) -> Tensor:
        del reverse
        if self.has_refiner and audio_start is None:
            raise ValueError("Refiner DiT layers require audio_start")
        if self.fuse_projections:
            for layer in self.layers:
                hidden = layer(hidden, positions, audio_start=audio_start)
            return self.norm(hidden)
        for layer in self.layers:
            if hasattr(layer, "self_attn"):
                hidden = layer(hidden, position_embeddings=positions, attention_mask=mask)
            else:
                hidden = layer(hidden, position_embeddings=positions)
        return self.norm(hidden)


__all__ = ["AceQwen35Tower"]
