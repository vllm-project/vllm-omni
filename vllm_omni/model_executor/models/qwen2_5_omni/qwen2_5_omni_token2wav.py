# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

############################
#      Start Token2Wav     #
############################

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.models.qwen2_5_omni.configuration_qwen2_5_omni import (
    Qwen2_5OmniBigVGANConfig,
    Qwen2_5OmniDiTConfig,
    Qwen2_5OmniToken2WavConfig,
)
from transformers.models.qwen2_5_omni.modeling_qwen2_5_omni import Qwen2_5OmniPreTrainedModel

# Bring in HF base classes, configs and utilities used below
from transformers.utils.logging import get_logger as _hf_get_logger
from vllm.config import VllmConfig
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import QKVParallelLinear
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.models.interfaces import SupportsPP
from vllm.model_executor.models.utils import AutoWeightsLoader as _Vllm_AutoWeightsLoader
from vllm.model_executor.models.utils import WeightsMapper as _Vllm_WeightsMapper
from vllm.model_executor.models.utils import init_vllm_registered_model as _vllm_init_vllm_registered_model
from vllm.model_executor.models.utils import maybe_prefix as _vllm_maybe_prefix
from vllm.platforms import current_platform
from vllm.sequence import IntermediateTensors

from vllm_omni.model_executor.layers.timestep_embedding import DiTTimestepEmbedding
from vllm_omni.model_executor.models.common.alias_free_activation import AliasFreeActivation1d
from vllm_omni.model_executor.models.common.ecapa_tdnn import ECAPATimeDelayNet
from vllm_omni.model_executor.models.common.snake_activation import SnakeBeta
from vllm_omni.model_executor.models.qwen2_5_omni.audio_length import cap_and_align_mel_length, resolve_max_mel_frames


# Provide a no-op auto_docstring decorator to satisfy annotations if missing
def auto_docstring(func=None, **_kwargs):
    if func is None:

        def wrapper(f):
            return f

        return wrapper
    return func


# HF logger alias
logger = _hf_get_logger(__name__)


# Using custom RoPE, will use LlamaRotaryEmbedding next version
class Qwen2_5OmniDiTRotaryEmbedding(nn.Module):
    def __init__(self, dim, base=10000):
        super().__init__()

        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, x):
        batch_size, seq_len = x.shape[0], x.shape[1]
        t = torch.arange(seq_len, device=x.device)
        device_type = x.device.type
        device_type = device_type if device_type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            freqs = t.unsqueeze(1).float() @ self.inv_freq.unsqueeze(0).float()
            freqs = torch.stack((freqs, freqs), dim=-1)
            freqs = freqs.reshape(*freqs.shape[:-2], -1)
            freqs = freqs.repeat(batch_size, *([1] * freqs.dim()))
            cos = freqs.cos()
            sin = freqs.sin()

        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype)


class DiTInputEmbedding(nn.Module):
    def __init__(self, config: Qwen2_5OmniDiTConfig):
        super().__init__()
        self.proj = nn.Linear(
            config.mel_dim + config.enc_dim + config.enc_emb_dim + config.emb_dim,
            config.hidden_size,
        )
        self.spk_encoder = ECAPATimeDelayNet(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        speaker_embedding: torch.Tensor,
        condition_vector: torch.Tensor,
        code_embed: torch.Tensor,
        drop_audio_cond: bool | None = False,
        code_embed_uncond: bool | None = None,
        apply_cfg: bool | None = True,
    ):
        if apply_cfg:
            hidden_states = torch.cat([hidden_states, hidden_states], dim=0)
            speaker_embedding = torch.cat([speaker_embedding, torch.zeros_like(speaker_embedding)], dim=0)
            condition_vector = torch.cat([condition_vector, torch.zeros_like(condition_vector)], dim=0)
            code_embed = torch.cat([code_embed, code_embed_uncond], dim=0)
        elif drop_audio_cond:  # cfg for cond audio
            condition_vector = torch.zeros_like(condition_vector)
            speaker_embedding = torch.zeros_like(speaker_embedding)
        condition_vector = self.spk_encoder(condition_vector).unsqueeze(1).repeat(1, hidden_states.size(1), 1)
        hidden_states = self.proj(torch.cat((hidden_states, condition_vector, code_embed, speaker_embedding), dim=-1))

        return hidden_states


# Transformer backbone using DiT blocks
class DiTCodecEmbedding(nn.Module):
    def __init__(self, codec_num_embeds, codec_dim, repeats):
        super().__init__()
        self.repeats = repeats
        self.codec_embed = nn.Embedding(codec_num_embeds + 1, codec_dim)

    def forward(self, code, drop_code=False):
        if drop_code:
            code = torch.zeros_like(code)
        code_embed = self.codec_embed(code)

        code_embed = torch.repeat_interleave(code_embed, repeats=self.repeats, dim=1)
        return code_embed


# AdaLayerNormZero
# return with modulated x for attn input, and params for later mlp modulation
class Qwen2_5_OmniAdaLayerNormZero(nn.Module):
    def __init__(self, dim):
        super().__init__()

        self.silu = nn.SiLU()
        self.linear = nn.Linear(dim, dim * 6)

        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)

    def forward(self, hidden_states, emb=None):
        emb = self.linear(self.silu(emb))
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = torch.chunk(emb, 6, dim=1)

        hidden_states = self.norm(hidden_states) * (1 + scale_msa[:, None]) + shift_msa[:, None]
        return hidden_states, gate_msa, shift_mlp, scale_mlp, gate_mlp


# AdaLayerNormZero for final layer
# return only with modulated x for attn input, cuz no more mlp modulation
class Qwen2_5_OmniAdaLayerNormZero_Final(nn.Module):
    def __init__(self, dim):
        super().__init__()

        self.silu = nn.SiLU()
        self.linear = nn.Linear(dim, dim * 2)

        self.norm = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)

    def forward(self, hidden_states, emb):
        emb = self.linear(self.silu(emb))
        scale, shift = torch.chunk(emb, 2, dim=1)

        hidden_states = self.norm(hidden_states) * (1 + scale)[:, None, :] + shift[:, None, :]
        return hidden_states


def _cache_bf16_weight(layer: nn.Module) -> None:
    weight = layer.weight
    cached = weight.detach().bfloat16() if weight.is_cuda and weight.dtype == torch.float32 else None
    layer.register_buffer("_dit_bf16_weight", cached, persistent=False)


def _project(layer: nn.Module, x: torch.Tensor) -> torch.Tensor:
    weight = getattr(layer, "_dit_bf16_weight", None)
    if (
        weight is None
        or torch.is_grad_enabled()
        or x.dtype != torch.float32
        or not x.is_cuda
        or weight.device != x.device
        or weight.dtype != torch.bfloat16
        or not x.is_contiguous()
        or x.numel() < 64 * x.shape[-1]
    ):
        return layer(x)

    y = torch.mm(x.view(-1, x.shape[-1]).bfloat16(), weight.T, out_dtype=torch.float32)
    if layer.bias is not None:
        y.add_(layer.bias)
    return y.view(*x.shape[:-1], -1)


# FeedForward
class DiTMLP(nn.Module):
    def __init__(self, dim, mult=4, dropout=0.0):
        super().__init__()
        inner_dim = int(dim * mult)

        self.ff = nn.ModuleList(
            [
                nn.Linear(dim, inner_dim),
                nn.GELU(approximate="tanh"),
                nn.Dropout(dropout),
                nn.Linear(inner_dim, dim),
            ]
        )

    def forward(self, hidden_states):
        up, activation, dropout, down = self.ff
        return _project(down, dropout(activation(_project(up, hidden_states))))


# Modified from Llama with a different rotate function, will fixed in next release
def apply_rotary_pos_emb(q, k, cos, sin, position_ids=None, unsqueeze_dim=1):
    """Applies Rotary Position Embedding to the query and key tensors.

    Args:
        q (`torch.Tensor`): The query tensor.
        k (`torch.Tensor`): The key tensor.
        cos (`torch.Tensor`): The cosine part of the rotary embedding.
        sin (`torch.Tensor`): The sine part of the rotary embedding.
        position_ids (`torch.Tensor`, *optional*):
            Deprecated and unused.
        unsqueeze_dim (`int`, *optional*, defaults to 1):
            The 'unsqueeze_dim' argument specifies the dimension along which to
            unsqueeze cos[position_ids] and sin[position_ids] so that they can be
            properly broadcasted to the dimensions of q and k. For example, note
            that cos[position_ids] and sin[position_ids] have the shape
            [batch_size, seq_len, head_dim]. Then, if q and k have the shape
            [batch_size, heads, seq_len, head_dim], then setting unsqueeze_dim=1
            makes cos[position_ids] and sin[position_ids] broadcastable to the
            shapes of q and k. Similarly, if q and k have the shape
            [batch_size, seq_len, heads, head_dim], then set unsqueeze_dim=2.
    Returns:
        `tuple(torch.Tensor)` comprising of the query and key tensors rotated
        using the Rotary Position Embedding.
    """

    def rotate_half_codec(x):
        # x = rearrange(x, "... (d r) -> ... d r", r=2)
        x = x.reshape(*x.shape[:-1], -1, 2)
        x1, x2 = x.unbind(dim=-1)
        x = torch.stack((-x2, x1), dim=-1)
        return x.reshape(*x.shape[:-2], -1)

    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_embed = (q * cos) + (rotate_half_codec(q) * sin)
    k_embed = (k * cos) + (rotate_half_codec(k) * sin)
    return q_embed, k_embed


def block_sparse_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_size: int,
    look_backward_block: int = 0,
    look_ahead_block: int = 0,
) -> torch.Tensor:
    """Attention where each block of ``block_size`` queries attends to its own
    block plus ``look_backward_block`` blocks before and ``look_ahead_block``
    blocks after it.

    This is equivalent to dense SDPA with the mask
    ``(block_j - block_i >= -look_backward_block) & (block_j - block_i <= look_ahead_block)``,
    but only computes the kept key blocks instead of materializing an (n, n)
    mask for every layer. q/k/v and the result are ``(batch, heads, seq, dim)``.
    """
    batch_size, num_heads, seq_len, head_dim = query.shape
    num_blocks = -(-seq_len // block_size)
    pad = num_blocks * block_size - seq_len
    if pad:
        query, key, value = (F.pad(t, (0, 0, 0, pad)) for t in (query, key, value))
    blocked_shape = (batch_size, num_heads, num_blocks, block_size, head_dim)
    query = query.view(blocked_shape)
    key = key.view(blocked_shape)
    value = value.view(blocked_shape)

    # Some key is masked only when the last block is padded or a neighbour
    # block is shifted past either end, both known from these Python ints, so
    # the mask decision needs no device sync.
    has_neighbours = look_backward_block > 0 or look_ahead_block > 0
    key_valid = None
    if pad or has_neighbours:
        # key_valid[b, j] is False for padded positions (only in the last block).
        key_valid = torch.ones(num_blocks, block_size, dtype=torch.bool, device=query.device)
        if pad:
            key_valid[-1, block_size - pad :] = False

    if not has_neighbours:
        # Own block only (most layers): attend to the blocked keys directly.
        keys, values, valid = key, value, key_valid
    else:
        keys, values, valids = [], [], []
        for offset in range(-look_backward_block, look_ahead_block + 1):
            if offset == 0:
                keys.append(key)
                values.append(value)
                valids.append(key_valid)
                continue
            # Key block i + offset for each query block i; blocks past either
            # end are zero-filled and masked out.
            shifted_key = torch.zeros_like(key)
            shifted_value = torch.zeros_like(value)
            valid = torch.zeros_like(key_valid)
            if offset > 0:
                shifted_key[:, :, : num_blocks - offset] = key[:, :, offset:]
                shifted_value[:, :, : num_blocks - offset] = value[:, :, offset:]
                valid[: num_blocks - offset] = key_valid[offset:]
            else:
                shifted_key[:, :, -offset:] = key[:, :, : num_blocks + offset]
                shifted_value[:, :, -offset:] = value[:, :, : num_blocks + offset]
                valid[-offset:] = key_valid[: num_blocks + offset]
            keys.append(shifted_key)
            values.append(shifted_value)
            valids.append(valid)
        keys = torch.cat(keys, dim=3)
        values = torch.cat(values, dim=3)
        valid = torch.cat(valids, dim=1)
    # Every query block keeps at least its own block, so no row is fully masked.
    mask = None if valid is None else valid.view(1, 1, num_blocks, 1, -1)

    out = F.scaled_dot_product_attention(query, keys, values, attn_mask=mask)
    return out.reshape(batch_size, num_heads, num_blocks * block_size, head_dim)[:, :, :seq_len]


class DiTAttention(nn.Module):
    def __init__(self, config: Qwen2_5OmniDiTConfig, prefix: str = ""):
        super().__init__()

        self.config = config
        self.dim = config.hidden_size
        self.heads = config.num_attention_heads
        self.inner_dim = config.head_dim * config.num_attention_heads
        self.dropout = config.dropout
        self.is_causal = False

        self.qkv_proj = QKVParallelLinear(
            hidden_size=self.dim,
            head_size=config.head_dim,
            total_num_heads=self.heads,
            bias=True,
            prefix=f"{prefix}.qkv_proj",
            disable_tp=True,
            return_bias=False,
        )
        self.to_out = nn.ModuleList([nn.Linear(self.inner_dim, self.dim), nn.Dropout(config.dropout)])

    def forward(
        self,
        hidden_states,  # noised input x
        position_embeddings=None,  # rotary position embedding for x
        block_size: int | None = None,
        look_backward_block: int = 0,
        look_ahead_block: int = 0,
    ) -> torch.Tensor:
        batch_size = hidden_states.shape[0]

        qkv = _project(self.qkv_proj, hidden_states)
        query, key, value = qkv.split([self.inner_dim, self.inner_dim, self.inner_dim], dim=-1)

        # attention
        inner_dim = key.shape[-1]
        head_dim = inner_dim // self.heads
        query = query.view(batch_size, -1, self.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, self.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, self.heads, head_dim).transpose(1, 2)

        # apply rotary position embedding
        # Due to training process, only first head is applied with RoPE,
        # will be fixed at next release
        cos, sin = position_embeddings
        query[:, :1], key[:, :1] = apply_rotary_pos_emb(query[:, :1], key[:, :1], cos, sin)

        # The DiT only attends within a window of mel blocks, so run block
        # sparse attention instead of a dense (n, n) masked SDPA.
        attention_weights = block_sparse_attention(
            query,
            key,
            value,
            block_size=block_size,
            look_backward_block=look_backward_block,
            look_ahead_block=look_ahead_block,
        )
        attention_weights = attention_weights.transpose(1, 2).reshape(batch_size, -1, self.heads * head_dim)
        attention_weights = attention_weights.to(query.dtype)

        # linear proj
        attention_output = _project(self.to_out[0], attention_weights)
        attention_output = self.to_out[1](attention_output)

        return attention_output


class DiTDecoderLayer(nn.Module):
    def __init__(self, config: Qwen2_5OmniDiTConfig, look_ahead_block=0, look_backward_block=0):
        super().__init__()
        self.attn_norm = Qwen2_5_OmniAdaLayerNormZero(config.hidden_size)

        self.attn = DiTAttention(config)
        self.look_ahead_block = look_ahead_block
        self.look_backward_block = look_backward_block
        self.ff_norm = nn.LayerNorm(config.hidden_size, elementwise_affine=False, eps=1e-6)
        self.ff = DiTMLP(dim=config.hidden_size, mult=config.ff_mult, dropout=config.dropout)

    def forward(
        self, hidden_states, timestep, position_embeddings=None, block_size=None
    ):  # x: noised input, t: time embedding
        # pre-norm & modulation for attention input
        norm, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.attn_norm(hidden_states, emb=timestep)

        # attention
        attn_output = self.attn(
            hidden_states=norm,
            position_embeddings=position_embeddings,
            block_size=block_size,
            look_backward_block=self.look_backward_block,
            look_ahead_block=self.look_ahead_block,
        )

        # process attention output for input x
        hidden_states = hidden_states + gate_msa.unsqueeze(1) * attn_output

        norm = self.ff_norm(hidden_states) * (1 + scale_mlp[:, None]) + shift_mlp[:, None]
        ff_output = self.ff(norm)
        hidden_states = hidden_states + gate_mlp.unsqueeze(1) * ff_output

        return hidden_states


# SnakeBeta, UpSample1d, DownSample1d, AliasFreeActivation1d (formerly
# TorchActivation1d) are now provided by the shared ``common`` modules.
# See: vllm_omni/model_executor/models/common/{snake_activation,alias_free_activation}.py


class AMPBlock(torch.nn.Module):
    def __init__(
        self,
        channels,
        kernel_size=3,
        dilation=(1, 3, 5),
    ):
        super().__init__()

        self.convs1 = nn.ModuleList(
            [
                nn.Conv1d(
                    channels,
                    channels,
                    kernel_size,
                    1,
                    dilation=dilation[0],
                    padding=self._get_padding(kernel_size, dilation[0]),
                ),
                nn.Conv1d(
                    channels,
                    channels,
                    kernel_size,
                    1,
                    dilation=dilation[1],
                    padding=self._get_padding(kernel_size, dilation[1]),
                ),
                nn.Conv1d(
                    channels,
                    channels,
                    kernel_size,
                    1,
                    dilation=dilation[2],
                    padding=self._get_padding(kernel_size, dilation[2]),
                ),
            ]
        )

        self.convs2 = nn.ModuleList(
            [
                nn.Conv1d(
                    channels,
                    channels,
                    kernel_size,
                    1,
                    dilation=1,
                    padding=self._get_padding(kernel_size, 1),
                ),
                nn.Conv1d(
                    channels,
                    channels,
                    kernel_size,
                    1,
                    dilation=1,
                    padding=self._get_padding(kernel_size, 1),
                ),
                nn.Conv1d(
                    channels,
                    channels,
                    kernel_size,
                    1,
                    dilation=1,
                    padding=self._get_padding(kernel_size, 1),
                ),
            ]
        )

        self.num_layers = len(self.convs1) + len(self.convs2)  # total number of conv layers

        self.activations = nn.ModuleList(
            [AliasFreeActivation1d(activation=SnakeBeta(channels)) for _ in range(self.num_layers)]
        )

    def _get_padding(self, kernel_size, dilation=1):
        return int((kernel_size * dilation - dilation) / 2)

    def forward(self, hidden_states):
        acts1, acts2 = self.activations[::2], self.activations[1::2]
        for conv1, conv2, act1, act2 in zip(self.convs1, self.convs2, acts1, acts2):
            residual = hidden_states
            hidden_states = act1(hidden_states)
            hidden_states = conv1(hidden_states)
            hidden_states = act2(hidden_states)
            hidden_states = conv2(hidden_states)
            hidden_states = residual + hidden_states

        return hidden_states


@auto_docstring(
    custom_intro="""
    The full Qwen2.5Omni Token2WavBigVGAN model. Which take mel spectrogram
    as input and predict waveform.
    """
)
class Qwen2_5OmniToken2WavBigVGANModel(Qwen2_5OmniPreTrainedModel):
    config: Qwen2_5OmniBigVGANConfig

    def __init__(self, config: Qwen2_5OmniBigVGANConfig):
        super().__init__(config)
        self.num_residual_blocks = len(config.resblock_kernel_sizes)
        self.num_upsample_layers = len(config.upsample_rates)

        self.conv_pre = nn.Conv1d(config.mel_dim, config.upsample_initial_channel, 7, 1, padding=3)

        # Removing extra ModuleList breaks official state dict
        ups = [
            nn.ModuleList(
                [
                    nn.ConvTranspose1d(
                        config.upsample_initial_channel // (2**layer_idx),
                        config.upsample_initial_channel // (2 ** (layer_idx + 1)),
                        kernel_size,
                        stride,
                        padding=(kernel_size - stride) // 2,
                    )
                ]
            )
            for layer_idx, (stride, kernel_size) in enumerate(zip(config.upsample_rates, config.upsample_kernel_sizes))
        ]
        self.ups = nn.ModuleList(ups)

        self.resblocks = nn.ModuleList(
            [
                AMPBlock(
                    config.upsample_initial_channel // (2 ** (layer_idx + 1)),
                    kernel_size,
                    dilation,
                )
                for layer_idx in range(self.num_upsample_layers)
                for kernel_size, dilation in zip(config.resblock_kernel_sizes, config.resblock_dilation_sizes)
            ]
        )

        self.activation_post = AliasFreeActivation1d(
            activation=SnakeBeta(config.upsample_initial_channel // (2**self.num_upsample_layers))
        )
        self.conv_post = nn.Conv1d(
            config.upsample_initial_channel // (2**self.num_upsample_layers),
            1,
            7,
            1,
            padding=3,
            bias=False,
        )

    def normalize_spectrogram(self, spectrogram, max_value, min_db):
        return torch.clamp(
            (2 * max_value) * ((spectrogram - min_db) / (-min_db)) - max_value,
            -max_value,
            max_value,
        )

    def amplitude_to_db(self, amplitude, min_db_level):
        min_level = torch.exp(
            torch.tensor(
                min_db_level / 20.0 * np.log(10),
                device=amplitude.device,
                dtype=amplitude.dtype,
            )
        )
        return 20 * torch.log10(torch.clamp(amplitude, min=min_level))

    def process_mel_spectrogram(self, mel_spectrogram):
        amplitude_spectrum = torch.exp(mel_spectrogram)
        decibel_spectrum = self.amplitude_to_db(amplitude_spectrum, -115) - 20
        return self.normalize_spectrogram(decibel_spectrum, 1, -115)

    def forward(self, mel_spectrogram):
        processed_spectrogram = self.process_mel_spectrogram(mel_spectrogram)
        hidden_representation = self.conv_pre(processed_spectrogram)

        for layer_index in range(self.num_upsample_layers):
            hidden_representation = self.ups[layer_index][0](hidden_representation)
            residual_output = sum(
                self.resblocks[layer_index * self.num_residual_blocks + block_index](hidden_representation)
                for block_index in range(self.num_residual_blocks)
            )
            residual_output = residual_output / self.num_residual_blocks
            hidden_representation = residual_output

        hidden_representation = self.activation_post(hidden_representation)
        output_waveform = self.conv_post(hidden_representation)
        return torch.clamp(output_waveform, min=-1.0, max=1.0).squeeze().cpu()


class RungeKutta4ODESolver:
    EVALS_PER_INTERVAL = 4

    def __init__(self, function, initial_value):
        self.function = function
        self.initial_value = initial_value

        self._one_third = 1 / 3
        self._two_thirds = 2 / 3

    def _rk4_step(
        self,
        function,
        time_start,
        time_step,
        time_end,
        value_start,
        function_value_start=None,
    ):
        k1 = function_value_start if function_value_start is not None else function(time_start, value_start)
        k2 = function(
            time_start + time_step * self._one_third,
            value_start + time_step * k1 * self._one_third,
        )
        k3 = function(
            time_start + time_step * self._two_thirds,
            value_start + time_step * (k2 - k1 * self._one_third),
        )
        k4 = function(time_end, value_start + time_step * (k1 - k2 + k3))
        return (k1 + 3 * (k2 + k3) + k4) * time_step / 8

    def _compute_step(self, function, time_start, time_step, time_end, value_start):
        function_value_start = function(time_start, value_start)
        return (
            self._rk4_step(
                function,
                time_start,
                time_step,
                time_end,
                value_start,
                function_value_start=function_value_start,
            ),
            function_value_start,
        )

    def _linear_interpolation(self, time_start, time_end, value_start, value_end, time_point):
        if time_point == time_start:
            return value_start
        if time_point == time_end:
            return value_end
        weight = (time_point - time_start) / (time_end - time_start)
        return value_start + weight * (value_end - value_start)

    def integrate(self, time_points):
        solution = torch.empty(
            len(time_points),
            *self.initial_value.shape,
            dtype=self.initial_value.dtype,
            device=self.initial_value.device,
        )
        solution[0] = self.initial_value

        current_index = 1
        current_value = self.initial_value
        for time_start, time_end in zip(time_points[:-1], time_points[1:]):
            time_step = time_end - time_start
            delta_value, _ = self._compute_step(self.function, time_start, time_step, time_end, current_value)
            next_value = current_value + delta_value

            while current_index < len(time_points) and time_end >= time_points[current_index]:
                solution[current_index] = self._linear_interpolation(
                    time_start,
                    time_end,
                    current_value,
                    next_value,
                    time_points[current_index],
                )
                current_index += 1

            current_value = next_value

        return solution


class EulerODESolver:
    """First-order explicit Euler integrator (1 function eval per interval).

    Same ``integrate(time_points)`` contract as :class:`RungeKutta4ODESolver`.
    The trajectory is only recorded at the grid points; there is no
    mid-interval interpolation because ``sample()`` reads ``solution[-1]``.
    """

    EVALS_PER_INTERVAL = 1

    def __init__(self, function, initial_value):
        self.function = function
        self.initial_value = initial_value

    def integrate(self, time_points):
        solution = torch.empty(
            len(time_points),
            *self.initial_value.shape,
            dtype=self.initial_value.dtype,
            device=self.initial_value.device,
        )
        solution[0] = self.initial_value

        current_value = self.initial_value
        for idx, (time_start, time_end) in enumerate(zip(time_points[:-1], time_points[1:])):
            time_step = time_end - time_start
            current_value = current_value + self.function(time_start, current_value) * time_step
            solution[idx + 1] = current_value

        return solution


class MidpointODESolver:
    """Second-order explicit midpoint integrator (2 function evals per interval).

    Same ``integrate(time_points)`` contract as :class:`RungeKutta4ODESolver`;
    like :class:`EulerODESolver`, only grid-point values are recorded.
    """

    EVALS_PER_INTERVAL = 2

    def __init__(self, function, initial_value):
        self.function = function
        self.initial_value = initial_value

    def integrate(self, time_points):
        solution = torch.empty(
            len(time_points),
            *self.initial_value.shape,
            dtype=self.initial_value.dtype,
            device=self.initial_value.device,
        )
        solution[0] = self.initial_value

        current_value = self.initial_value
        for idx, (time_start, time_end) in enumerate(zip(time_points[:-1], time_points[1:])):
            time_step = time_end - time_start
            k1 = self.function(time_start, current_value)
            k2 = self.function(time_start + time_step * 0.5, current_value + k1 * time_step * 0.5)
            current_value = current_value + k2 * time_step
            solution[idx + 1] = current_value

        return solution


#: Solvers selectable through the ``dit_integrator`` knob. ``"rk4"`` is the
#: released recipe and must keep resolving to the untouched
#: :class:`RungeKutta4ODESolver` so the default path stays bit-exact.
_ODE_SOLVERS: dict[str, Any] = {
    "rk4": RungeKutta4ODESolver,
    "midpoint": MidpointODESolver,
    "euler": EulerODESolver,
}


def _build_ode_solver(integrator: str, function, initial_value):
    """Build the ODE solver named by ``integrator`` (default ``"rk4"``)."""
    solver_cls = _ODE_SOLVERS.get(integrator)
    if solver_cls is None:
        names = ", ".join(sorted(_ODE_SOLVERS))
        raise ValueError(f"Unknown dit_integrator {integrator!r}; expected one of {names}")
    return solver_cls(function=function, initial_value=initial_value)


@auto_docstring(
    custom_intro="""
    The full Qwen2.5Omni Token2WavDiT model. Which take speech tokens as
    input and predict mel spectrogram.
    """
)
class Qwen2_5OmniToken2WavDiTModel(Qwen2_5OmniPreTrainedModel):
    config: Qwen2_5OmniDiTConfig
    _no_split_modules = ["DiTDecoderLayer"]

    def __init__(self, config: Qwen2_5OmniDiTConfig):
        super().__init__(config)
        self.mel_dim = config.mel_dim
        self.repeats = config.repeats
        self.time_embed = DiTTimestepEmbedding(config.hidden_size)

        self.text_embed = DiTCodecEmbedding(config.num_embeds, config.emb_dim, config.repeats)
        self.input_embed = DiTInputEmbedding(config)

        self.rotary_embed = Qwen2_5OmniDiTRotaryEmbedding(config.head_dim)

        self.hidden_size = config.hidden_size
        self.layers = config.num_hidden_layers
        self.block_size = config.block_size
        self.num_attention_heads = config.num_attention_heads

        self.transformer_blocks = nn.ModuleList()
        for i in range(config.num_hidden_layers):
            self.transformer_blocks.append(
                DiTDecoderLayer(
                    config,
                    look_ahead_block=1 if i in config.look_ahead_layers else 0,
                    look_backward_block=1 if i in config.look_backward_layers else 0,
                )
            )

        self.norm_out = Qwen2_5_OmniAdaLayerNormZero_Final(config.hidden_size)  # final modulation
        self.proj_out = nn.Linear(config.hidden_size, config.mel_dim)

    def forward(
        self,
        hidden_states,
        condition_vector,
        speaker_embedding,
        quantized_code,
        time_step,
        drop_audio_conditioning=False,
        drop_code=False,
        apply_cfg=True,
    ):
        batch_size = hidden_states.shape[0]
        if time_step.ndim == 0:
            time_step = time_step.repeat(batch_size)

        # Compute embeddings
        time_embedding = self.time_embed(time_step)
        text_embedding = self.text_embed(quantized_code, drop_code=False if apply_cfg else drop_code)
        text_embedding_unconditioned = self.text_embed(quantized_code, drop_code=True) if apply_cfg else None

        hidden_states = self.input_embed(
            hidden_states,
            speaker_embedding,
            condition_vector,
            text_embedding,
            drop_audio_cond=drop_audio_conditioning,
            code_embed_uncond=text_embedding_unconditioned,
            apply_cfg=apply_cfg,
        )

        # Compute positional encodings
        position_embeddings = self.rotary_embed(hidden_states)

        # Transformer blocks
        for transformer_block in self.transformer_blocks:
            hidden_states = transformer_block(
                hidden_states,
                time_embedding,
                position_embeddings=position_embeddings,
                block_size=self.block_size,
            )

        hidden_states = self.norm_out(hidden_states, time_embedding)
        output = self.proj_out(hidden_states)

        return output

    def sample(
        self,
        conditioning_vector,
        reference_mel_spectrogram,
        quantized_code,
        num_steps=10,
        guidance_scale=0.5,
        sway_coefficient=-1.0,
        integrator: str = "rk4",
        max_mel_frames: int | None = None,
    ):
        max_mel_frames = resolve_max_mel_frames(max_mel_frames, default=30000)
        target_code_len, target_duration = cap_and_align_mel_length(
            code_len=int(quantized_code.shape[1]),
            repeats=int(self.repeats),
            max_mel_frames=max_mel_frames,
        )
        if int(quantized_code.shape[1]) != target_code_len:
            quantized_code = quantized_code[:, :target_code_len]

        initial_state = torch.randn(
            [1, target_duration, self.mel_dim],
            dtype=reference_mel_spectrogram.dtype,
            device=quantized_code.device,
        )
        batch_size = reference_mel_spectrogram.shape[0]
        conditioning_vector = conditioning_vector.unsqueeze(1).repeat(1, target_duration, 1)

        if batch_size != 1:
            raise ValueError("Only batch size = 1 is currently supported")

        def ode_function(time_step, hidden_states):
            if guidance_scale < 1e-5:
                prediction = self(
                    hidden_states=hidden_states,
                    speaker_embedding=conditioning_vector,
                    condition_vector=reference_mel_spectrogram,
                    quantized_code=quantized_code,
                    time_step=time_step,
                    drop_audio_conditioning=False,
                    drop_code=False,
                    apply_cfg=False,
                )
                return prediction

            model_output = self(
                hidden_states=hidden_states,
                quantized_code=quantized_code,
                speaker_embedding=conditioning_vector,
                condition_vector=reference_mel_spectrogram,
                time_step=time_step,
                apply_cfg=True,
            )
            guided_prediction, null_prediction = torch.chunk(model_output, 2, dim=0)
            return guided_prediction + (guided_prediction - null_prediction) * guidance_scale

        initial_time = 0
        time_embedding = torch.linspace(
            initial_time,
            1,
            num_steps,
            device=quantized_code.device,
            dtype=conditioning_vector.dtype,
        )

        if sway_coefficient is not None:
            time_embedding += sway_coefficient * (torch.cos(torch.pi / 2 * time_embedding) - 1 + time_embedding)

        ode_solver = _build_ode_solver(integrator, function=ode_function, initial_value=initial_state)
        solution_trajectory = ode_solver.integrate(time_embedding)

        generated_waveform = solution_trajectory[-1]
        generated_mel_spectrogram = generated_waveform.permute(0, 2, 1)
        return generated_mel_spectrogram

    def fast_block_sample(
        self,
        conditioning_vector: torch.Tensor,
        reference_mel_spectrogram: torch.Tensor,
        quantized_code: torch.Tensor,
        y0: torch.Tensor,
        num_steps: int = 10,
        guidance_scale: float = 0.5,
        sway_coefficient: float | None = -1.0,
        integrator: str = "rk4",
    ) -> torch.Tensor:
        """
        Block-wise ODE sampling starting from provided initial state y0.

        Args:
            conditioning_vector: (B, enc_emb_dim)
            reference_mel_spectrogram: (B, T_ref, mel_dim)
            quantized_code: (B, T_code)
            y0: (B, T_target, mel_dim) initial state for ODE
        Returns:
            mel: (B, mel_dim, T_target)
        """
        initial_state = y0.to(quantized_code.device)
        batch_size = reference_mel_spectrogram.shape[0]
        conditioning_vector = conditioning_vector.unsqueeze(1).repeat(1, initial_state.shape[1], 1)

        if batch_size != 1:
            raise ValueError("Only batch size = 1 is currently supported")

        def ode_function(time_step, hidden_states):
            if guidance_scale < 1e-5:
                prediction = self(
                    hidden_states=hidden_states,
                    speaker_embedding=conditioning_vector,
                    condition_vector=reference_mel_spectrogram,
                    quantized_code=quantized_code,
                    time_step=time_step,
                    drop_audio_conditioning=False,
                    drop_code=False,
                )
                return prediction

            model_output = self(
                hidden_states=hidden_states,
                quantized_code=quantized_code,
                speaker_embedding=conditioning_vector,
                condition_vector=reference_mel_spectrogram,
                time_step=time_step,
                apply_cfg=True,
            )
            guided_prediction, null_prediction = torch.chunk(model_output, 2, dim=0)
            return guided_prediction + (guided_prediction - null_prediction) * guidance_scale

        initial_time = 0
        time_embedding = torch.linspace(
            initial_time,
            1,
            num_steps,
            device=quantized_code.device,
            dtype=conditioning_vector.dtype,
        )

        if sway_coefficient is not None:
            time_embedding += sway_coefficient * (torch.cos(torch.pi / 2 * time_embedding) - 1 + time_embedding)

        ode_solver = _build_ode_solver(integrator, function=ode_function, initial_value=initial_state)
        solution_trajectory = ode_solver.integrate(time_embedding)

        generated_waveform = solution_trajectory[-1]
        generated_mel_spectrogram = generated_waveform.permute(0, 2, 1)
        return generated_mel_spectrogram

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        stacked_params_mapping = [
            # (param_name, shard_name, shard_id)
            # self-attn
            (".qkv_proj", ".to_q", "q"),
            (".qkv_proj", ".to_k", "k"),
            (".qkv_proj", ".to_v", "v"),
        ]

        params_dict = dict(self.named_parameters())

        loaded_params = set[str]()
        for name, loaded_weight in weights:
            for param_name, weight_name, shard_id in stacked_params_mapping:
                if weight_name not in name:
                    continue
                name = name.replace(weight_name, param_name)
                param = params_dict[name]
                weight_loader = param.weight_loader
                weight_loader(param, loaded_weight, shard_id)
                break
            else:
                param = params_dict[name]
                weight_loader = getattr(param, "weight_loader", default_weight_loader)
                weight_loader(param, loaded_weight)
            loaded_params.add(name)
        return loaded_params


@auto_docstring(
    custom_intro="""
    The full Qwen2.5Omni Token2Wav model. Consists a DiT model take speech
    tokens as input and predict mel spectrogram and a BigVGAN vocoder take
    mel spectrogram as input and predict waveform.
    """
)
class Qwen2_5OmniToken2WavModel(Qwen2_5OmniPreTrainedModel):
    config: Qwen2_5OmniToken2WavConfig
    base_model_prefix = "model"
    _no_split_modules = [
        "Qwen2_5OmniToken2WavDiTModel",
        "Qwen2_5OmniToken2WavBigVGANModel",
    ]

    def __init__(self, config: Qwen2_5OmniToken2WavConfig):
        super().__init__(config)
        attn_impl = config._attn_implementation
        if config._attn_implementation == "flash_attention_2":
            logger.warning_once(
                "Qwen2_5OmniToken2WavModel must inference with fp32, but "
                "flash_attention_2 only supports fp16 and bf16, "
                "attention implementation of Qwen2_5OmniToken2WavModel will "
                "fallback to sdpa."
            )
            attn_impl = "sdpa"
        elif config._attn_implementation == "eager":
            logger.warning_once(
                "Qwen2_5OmniToken2WavModel does not support eager attention implementation, fall back to sdpa"
            )
            attn_impl = "sdpa"
        self.code2wav_dit_model = Qwen2_5OmniToken2WavDiTModel._from_config(
            config.dit_config, attn_implementation=attn_impl
        )
        self.code2wav_bigvgan_model = Qwen2_5OmniToken2WavBigVGANModel._from_config(
            config.bigvgan_config, attn_implementation=attn_impl
        )

        # Streaming-related parameters aligned with Qwen2Code2wav
        self.factor = self.code2wav_dit_model.repeats  # 50Hz=2, 200Hz=4
        # default bs_mel depends on factor
        self.bs_mel = 24 if self.factor == 2 else 32
        self.bs_codec = self.bs_mel // self.factor
        self.past_cache_size = self.bs_mel * self.factor
        self.future_cache_size = self.bs_mel * 1
        self.batched_chunk = 3
        self.chunk_size = self.bs_mel * self.batched_chunk
        self.future_size = 20 if self.factor == 2 else 13

        # codec embedding size for masking EOS out-of-range
        try:
            self.codec_embed_size = self.code2wav_dit_model.text_embed.codec_embed.weight.size(0)
        except Exception:
            self.codec_embed_size = -1

        # vocoder hop length inferred from upsample rates
        try:
            ups = self.code2wav_bigvgan_model.config.upsample_rates
            hop = 1
            for r in ups:
                hop *= int(r)
            self.vocoder_hop = int(hop)
        except Exception:
            # fallback to commonly used value
            self.vocoder_hop = 240

    def forward(
        self,
        code,
        conditioning,
        reference_mel,
        num_steps=10,
        guidance_scale=0.5,
        sway_coefficient=-1.0,
        integrator: str = "rk4",
        max_mel_frames: int | None = None,
        **kwargs,
    ):
        """Generates a waveform from input code and conditioning parameters."""

        mel_spectrogram = self.code2wav_dit_model.sample(
            conditioning,
            reference_mel,
            code,
            num_steps=num_steps,
            guidance_scale=guidance_scale,
            sway_coefficient=sway_coefficient,
            integrator=integrator,
            max_mel_frames=max_mel_frames,
        ).to(self.code2wav_bigvgan_model.dtype)

        waveform = self.code2wav_bigvgan_model(mel_spectrogram).to(self.dtype)

        return waveform

    # ============== Chunked processing helpers (compat with qwen2_code2wav_dit) ==============  # noqa: E501
    @torch.inference_mode()
    def process_chunk_dit_batch(
        self,
        conditioning: torch.Tensor,
        reference_mel: torch.Tensor,
        code: torch.Tensor,
        y0: torch.Tensor,
        steps: int,
        integrator: str = "rk4",
    ) -> torch.Tensor:
        """
        Block-wise DiT: generate mel from initial state y0 for the given code slice.
        """
        # prevent codec out-of-range (eos)
        if self.codec_embed_size > 0:
            code = code.clone()
            code[code >= self.codec_embed_size] = 0
        mel = self.code2wav_dit_model.fast_block_sample(
            conditioning_vector=conditioning,
            reference_mel_spectrogram=reference_mel,
            quantized_code=code,
            y0=y0,
            num_steps=steps,
            integrator=integrator,
        )
        return mel.to(self.code2wav_bigvgan_model.dtype)

    @torch.inference_mode()
    def process_chunk_bigvgan_batch(self, mel_batch: torch.Tensor) -> torch.Tensor:
        """Vocoder batch: mel -> waveform."""
        return self.code2wav_bigvgan_model(mel_batch)

    @torch.inference_mode()
    def process_little_chunk(
        self,
        conditioning: torch.Tensor,
        reference_mel: torch.Tensor,
        codec_all: torch.Tensor,
        y_all: torch.Tensor,
        i: int,
        steps: int,
        prev_generated: torch.Tensor,
        finished: bool = False,
        integrator: str = "rk4",
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        """Streaming per small chunk: returns (mel_or_None, audio_slice)."""
        start_index = max(i * self.chunk_size - self.past_cache_size, 0)
        end_index = min(
            (i + 1) * self.chunk_size + self.future_cache_size,
            codec_all.shape[1] * self.factor,
        )

        y0 = y_all[:, start_index:end_index].reshape(1, -1, self.code2wav_dit_model.mel_dim).contiguous()
        codec = codec_all[:, start_index // self.factor : end_index // self.factor].reshape(1, -1).contiguous()

        # generate mel for current window (B, mel_dim, T)
        generated = self.process_chunk_dit_batch(
            conditioning=conditioning,
            reference_mel=reference_mel,
            code=codec,
            y0=y0,
            steps=steps,
            integrator=integrator,
        )

        # splice and vocode with 50Hz-style rules
        return self._process_chunk_for_50hz(
            i=i,
            start_index=start_index,
            end_index=end_index,
            finished=finished,
            prev_generated=prev_generated,
            generated=generated,
        )

    @torch.inference_mode()
    def process_chunk(
        self,
        conditioning: torch.Tensor,
        reference_mel: torch.Tensor,
        codec_all: torch.Tensor,
        y_all: torch.Tensor,
        i: int,
        steps: int,
        prev_generated: torch.Tensor | list[torch.Tensor],
        finished: bool = False,
        integrator: str = "rk4",
    ) -> tuple[torch.Tensor | list[torch.Tensor], torch.Tensor]:
        """High-level chunk API aligning to qwen2_code2wav_dit signature."""
        if not isinstance(prev_generated, torch.Tensor):
            prev_generated = prev_generated[0] if len(prev_generated) > 0 else None
        _mel, audio = self.process_little_chunk(
            conditioning=conditioning,
            reference_mel=reference_mel,
            codec_all=codec_all,
            y_all=y_all,
            i=i,
            steps=steps,
            prev_generated=prev_generated,
            finished=finished,
            integrator=integrator,
        )
        return _mel if _mel is not None else prev_generated, audio

    @torch.inference_mode()
    def _process_chunk_for_50hz(
        self,
        i: int,
        start_index: int,
        end_index: int,
        finished: bool,
        prev_generated: torch.Tensor | None,
        generated: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Align mel and audio boundaries for 50Hz-like streaming.

        Shapes:
          - generated: (B, mel_dim, T_window)
          - prev_generated: (B, mel_dim, T_prev)
        Returns:
          - mel_chunk: (B, mel_dim, T_chunk)
          - audio_slice: (T_audio_chunk,)
        """
        # Normalize dtype
        generated = generated.to(torch.float32)
        if i == 0:
            mel = generated[:, :, : self.chunk_size]
        elif finished:
            mel_trim = generated[:, :, self.past_cache_size :]
            mel = torch.cat([prev_generated[:, :, -self.future_size * 2 :], mel_trim], dim=2)
        else:
            if start_index == 0:
                mel_trim = generated[:, :, i * self.chunk_size : -self.future_cache_size]
            else:
                mel_trim = generated[:, :, self.past_cache_size : -self.future_cache_size]
            mel = torch.cat([prev_generated[:, :, -self.future_size * 2 :], mel_trim], dim=2)

        audio = self.code2wav_bigvgan_model(mel)
        if i == 0:
            audio_output = audio[: -self.future_size * self.vocoder_hop]
        elif finished:
            audio_output = audio[self.future_size * self.vocoder_hop :]
        else:
            audio_output = audio[self.future_size * self.vocoder_hop : -self.future_size * self.vocoder_hop]
        return mel, audio_output


# ================= vLLM-style wrapper for Token2Wav =================


# ---------------------------------------------------------------------------
# ODE solver knobs (deploy YAML: stage-2 ``hf_overrides``)
# ---------------------------------------------------------------------------

#: Sentinel distinguishing "argument not passed" from an explicit value, so
#: per-request arguments can still override the stage-level config.
_UNSET: Any = object()

_DEFAULT_DIT_NUM_STEPS = 10
_DEFAULT_DIT_GUIDANCE_SCALE = 0.5
_DEFAULT_DIT_SWAY_COEFFICIENT = -1.0
_DEFAULT_DIT_INTEGRATOR = "rk4"


def _resolve_dit_solver_knobs(hf_config: Any) -> dict[str, Any]:
    """Resolve the DiT ODE-solver knobs from the stage's HF config.

    The knobs arrive through the deploy YAML's per-stage ``hf_overrides``
    block. Absent keys keep the released recipe (RK4 over a 10-point grid,
    CFG 0.5, sway -1.0) so the default serving path stays bit-exact with
    upstream. ``dit_num_steps`` counts grid points: N points = N-1 solver
    intervals, and each interval costs 4 DiT evals on ``rk4``, 2 on
    ``midpoint`` and 1 on ``euler``. ``dit_sway_coefficient: null`` disables
    sway sampling.
    """
    num_steps = getattr(hf_config, "dit_num_steps", None)
    if num_steps is None:
        num_steps = _DEFAULT_DIT_NUM_STEPS
    elif not isinstance(num_steps, int) or isinstance(num_steps, bool) or num_steps < 2:
        raise ValueError(f"dit_num_steps must be an int >= 2, got {num_steps!r}")

    guidance = getattr(hf_config, "dit_guidance_scale", None)
    if guidance is None:
        guidance = _DEFAULT_DIT_GUIDANCE_SCALE
    elif not isinstance(guidance, (int, float)) or isinstance(guidance, bool) or guidance < 0:
        raise ValueError(f"dit_guidance_scale must be a number >= 0, got {guidance!r}")
    else:
        guidance = float(guidance)

    if "dit_sway_coefficient" in getattr(hf_config, "__dict__", {}):
        sway = hf_config.dit_sway_coefficient
        if sway is not None:
            if not isinstance(sway, (int, float)) or isinstance(sway, bool):
                raise ValueError(f"dit_sway_coefficient must be a number or null, got {sway!r}")
            sway = float(sway)
    else:
        sway = _DEFAULT_DIT_SWAY_COEFFICIENT

    integrator = getattr(hf_config, "dit_integrator", None) or _DEFAULT_DIT_INTEGRATOR
    if not isinstance(integrator, str) or integrator not in _ODE_SOLVERS:
        raise ValueError(f"dit_integrator must be one of {sorted(_ODE_SOLVERS)}, got {integrator!r}")

    return {
        "num_steps": num_steps,
        "guidance_scale": guidance,
        "sway_coefficient": sway,
        "integrator": integrator,
    }


class Qwen2_5OmniToken2WavForConditionalGenerationVLLM(nn.Module, SupportsPP):
    logger = init_logger(__name__)

    # Map HF weights -> vLLM module names
    hf_to_vllm_mapper = _Vllm_WeightsMapper(
        orig_to_new_prefix={
            # HF root is 'model.'
            "model.": "token2wav_model.",
        }
    )

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = ""):
        super().__init__()
        # Expect hf_config to be Token2Wav config
        self.config = vllm_config.model_config.hf_config

        # ODE solver knobs from the stage's hf_overrides block. Defaults keep
        # the released recipe bit-identical: RK4, 10 grid points, CFG 0.5,
        # sway -1.0.
        knobs = _resolve_dit_solver_knobs(self.config)
        self.dit_num_steps: int = knobs["num_steps"]
        self.dit_guidance_scale: float = knobs["guidance_scale"]
        self.dit_sway_coefficient: float | None = knobs["sway_coefficient"]
        self.dit_integrator: str = knobs["integrator"]
        if knobs != {
            "num_steps": _DEFAULT_DIT_NUM_STEPS,
            "guidance_scale": _DEFAULT_DIT_GUIDANCE_SCALE,
            "sway_coefficient": _DEFAULT_DIT_SWAY_COEFFICIENT,
            "integrator": _DEFAULT_DIT_INTEGRATOR,
        }:
            evals = (self.dit_num_steps - 1) * _ODE_SOLVERS[self.dit_integrator].EVALS_PER_INTERVAL
            self.logger.info(
                "Qwen2.5-Omni code2wav ODE solver overrides: num_steps=%d integrator=%s "
                "guidance_scale=%s sway_coefficient=%s (%d DiT evals per solve)",
                self.dit_num_steps,
                self.dit_integrator,
                self.dit_guidance_scale,
                self.dit_sway_coefficient,
                evals,
            )

        # Initialize underlying HF Token2Wav model via registry
        self.token2wav = _vllm_init_vllm_registered_model(
            vllm_config=vllm_config,
            prefix=_vllm_maybe_prefix(prefix, "token2wav_model"),
            hf_config=self.config,
            architectures=["Qwen2_5OmniToken2WavDiTModel"],
        )

        use_bf16 = vllm_config.additional_config.get("qwen25_dit_bf16", False)
        if not isinstance(use_bf16, bool):
            raise ValueError("qwen25_dit_bf16 must be a boolean")
        self.use_bf16_projections = (
            use_bf16 and current_platform.is_cuda() and current_platform.has_device_capability(80)
        )

        # Provide placeholder to align with vLLM runner expectations
        def _empty_intermediate_tensors():
            return None

        self.make_empty_intermediate_tensors = _empty_intermediate_tensors

    def get_language_model(self) -> torch.nn.Module:
        return self.token2wav

    def forward(
        self,
        code: torch.Tensor,
        conditioning: torch.Tensor,
        reference_mel: torch.Tensor,
        num_steps: Any = _UNSET,
        guidance_scale: Any = _UNSET,
        sway_coefficient: Any = _UNSET,
        integrator: Any = _UNSET,
        intermediate_tensors: IntermediateTensors | None = None,
        **kwargs,
    ) -> torch.Tensor:
        # Unset solver arguments fall back to the stage-level hf_overrides
        # knobs (released defaults when no config is present); explicit
        # per-request arguments still win.
        if num_steps is _UNSET:
            num_steps = self.dit_num_steps
        if guidance_scale is _UNSET:
            guidance_scale = self.dit_guidance_scale
        if sway_coefficient is _UNSET:
            sway_coefficient = self.dit_sway_coefficient
        if integrator is _UNSET:
            integrator = self.dit_integrator
        # Delegate to HF token2wav model
        return self.token2wav(
            code=code,
            conditioning=conditioning,
            reference_mel=reference_mel,
            num_steps=num_steps,
            guidance_scale=guidance_scale,
            sway_coefficient=sway_coefficient,
            integrator=integrator,
            **kwargs,
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:
        # Token2Wav outputs waveform; logits are not applicable
        return hidden_states

    def load_weights_without_buffers(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loader = _Vllm_AutoWeightsLoader(self)
        loaded = loader.load_weights(weights, mapper=self.hf_to_vllm_mapper)
        if self.use_bf16_projections:
            for block in self.token2wav.code2wav_dit_model.transformer_blocks:
                for layer in (block.attn.qkv_proj, block.attn.to_out[0], block.ff.ff[0], block.ff.ff[3]):
                    _cache_bf16_weight(layer)
        # Log load summary
        try:
            total_bytes = 0
            for _, param in self.named_parameters():
                if param is not None and param.data is not None:
                    total_bytes += param.data.numel() * param.data.element_size()
            device = next(self.parameters()).device
            self.logger.info(
                "[Model Loaded] name=%s, success=%s, size=%.2f MB, device=%s",
                self.__class__.__name__,
                True,
                total_bytes / (1024**2),
                str(device),
            )
        except Exception:
            pass
        return loaded

    def find_all_registers(self):
        """Find all persistent registered buffers in the model."""
        registers = {}

        # Match state_dict() by excluding non-persistent buffers.
        non_persistent_names = set()
        for module_name, module in self.named_modules():
            for buffer_name in getattr(module, "_non_persistent_buffers_set", set()):
                name = f"{module_name}.{buffer_name}" if module_name else buffer_name
                non_persistent_names.add(name)

        for name, buffer in self.named_buffers():
            if name not in non_persistent_names:
                registers[name] = {"name": name, "buffer": buffer}
        return registers

    # remove buffers from the weights and reload them after loading weights
    def remove_buffers_from_weights(self, weights: Iterable[tuple[str, torch.Tensor]], buffers: dict):
        weights_to_load = []
        for key, value in weights:
            if key in buffers:
                buffers[key]["buffer"] = value
                continue
            weights_to_load.append((key, value))
        return weights_to_load

    def reload_buffers_to_model(self, buffers: dict):
        """
        reload stored buffers from weights to model
        """
        loaded_buffers = set()
        for name, buf_val in self.named_buffers():
            if name in buffers:
                buf_val.copy_(buffers[name]["buffer"])
                loaded_buffers.add(name)
        return loaded_buffers

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]], spk_dict_path: str) -> set[str]:
        buffers = self.find_all_registers()
        weights_to_load = self.remove_buffers_from_weights(weights, buffers)
        loaded = self.load_weights_without_buffers(weights_to_load)
        loaded_buffers = self.reload_buffers_to_model(buffers)
        # merge loaded and loaded_buffers
        loaded.update(loaded_buffers)
        self.spk_dict = torch.load(spk_dict_path)
        return loaded

    # ============== Optional chunked helpers for API parity ==============
    @torch.inference_mode()
    def process_chunk_dit_batch(
        self,
        conditioning: torch.Tensor,
        reference_mel: torch.Tensor,
        code: torch.Tensor,
        y0: torch.Tensor,
        steps: int | None = None,
    ) -> torch.Tensor:
        return self.token2wav(
            code=code,
            conditioning=conditioning,
            reference_mel=reference_mel,
            num_steps=self.dit_num_steps if steps is None else steps,
            guidance_scale=self.dit_guidance_scale,
            sway_coefficient=self.dit_sway_coefficient,
            integrator=self.dit_integrator,
        )

    @torch.inference_mode()
    def process_chunk_bigvgan_batch(self, mel_batch: torch.Tensor) -> torch.Tensor | None:
        # BigVGAN is not part of this wrapper; return None for parity.
        return None

    @torch.inference_mode()
    def process_little_chunk(
        self,
        conditioning: torch.Tensor,
        reference_mel: torch.Tensor,
        codec_all: torch.Tensor,
        y_all: torch.Tensor,
        i: int,
        steps: int,
        prev_generated: torch.Tensor,
        finished: bool = False,
    ) -> tuple[torch.Tensor | None, torch.Tensor]:
        mel = self.token2wav(
            code=codec_all,
            conditioning=conditioning,
            reference_mel=reference_mel,
            num_steps=steps,
            guidance_scale=self.dit_guidance_scale,
            sway_coefficient=self.dit_sway_coefficient,
            integrator=self.dit_integrator,
        )
        return None, mel

    @torch.inference_mode()
    def process_chunk(
        self,
        conditioning: torch.Tensor,
        reference_mel: torch.Tensor,
        codec_all: torch.Tensor,
        y_all: torch.Tensor,
        i: int,
        steps: int,
        prev_generated: torch.Tensor | list[torch.Tensor],
        finished: bool = False,
    ) -> tuple[torch.Tensor | list[torch.Tensor], torch.Tensor]:
        _mel, out = self.process_little_chunk(
            conditioning=conditioning,
            reference_mel=reference_mel,
            codec_all=codec_all,
            y_all=y_all,
            i=i,
            steps=steps,
            prev_generated=(prev_generated if isinstance(prev_generated, torch.Tensor) else None),
            finished=finished,
        )
        return _mel if _mel is not None else prev_generated, out
