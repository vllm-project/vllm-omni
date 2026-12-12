# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Causal convolutional-transformer audio encoder shared by Fish Realtime1-Mini Thinker & ATD.

Architecture (matching ``fish_qwen3_audio_encoder`` and ``fish_atd_audio_encoder``):
- 3x stride-2 Conv2d over 100-frame blocks (``2 * n_window``) -> 13 tokens / 100 mel frames
- Linear ``conv_out`` -> ``d_model`` (1280)
- 32 Pre-LN Transformer layers with interleaved complex RoPE (``rope_base=10000``)
  and past-only sliding window attention (``attention_window_size=[255, 0]``)
- ``ln_post`` + 2-layer GELU MLP (``proj1`` -> ``proj2``) to ``output_dim``
  (2048 for Thinker, 2560 for ATD)

Supports two exact execution modes:
1. Packed varlen ``forward(input_features, feature_lens)`` — used for ATD's
   stateless 300-frame sliding windows and Thinker offline/batch clips.
2. Causal streaming ``forward_streaming(mel_chunk, cache, advance_cache=...)`` —
   used by Thinker to encode 1.0 s (100-frame = 13-token) blocks incrementally
   against a per-session 255-token ring KV cache (~41 MB/stream in BF16), and to
   encode sub-1 s eager-end tails with ``advance_cache=False`` so ``C_floor``
   rollbacks need zero encoder KV copies.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .audio_frontend import get_feat_extract_output_lengths

AudioAttentionWindow = tuple[int, int] | None


@dataclass(frozen=True)
class AudioBlockBatch:
    aftercnn_lens: Tensor
    block_lengths: Tensor
    padded_feature: Tensor
    padded_mask_after_cnn: Tensor


@dataclass(frozen=True)
class AudioAttentionSegments:
    cu_seqlens: Tensor
    max_seqlen: int
    lengths: list[int]


class StreamingAudioEncoderCache:
    """Fixed-capacity per-session ring KV cache for causal streaming audio encoding.

    For Thinker (32 layers, 20 heads, head_dim=64, window_left=255, BF16):
    ``32 * 255 * 20 * 64 * 2 * 2 ~= 41.8 MB`` per active duplex session.
    """

    def __init__(
        self,
        num_layers: int,
        max_window: int,
        num_heads: int,
        head_dim: int,
        *,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.bfloat16,
    ) -> None:
        if max_window < 0:
            raise ValueError(f"max_window must be >= 0, got {max_window}")
        self.num_layers = int(num_layers)
        self.max_window = int(max_window)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.device = torch.device(device)
        self.dtype = dtype
        shape = (self.num_layers, self.max_window, self.num_heads, self.head_dim)
        self.k_ring = torch.zeros(shape, device=self.device, dtype=self.dtype)
        self.v_ring = torch.zeros(shape, device=self.device, dtype=self.dtype)
        self.position = 0
        self.valid_len = 0
        self.write_ptr = 0

    def reset(self) -> None:
        self.position = 0
        self.valid_len = 0
        self.write_ptr = 0

    def read_layer(self, layer_idx: int) -> tuple[Tensor, Tensor]:
        """Return chronological cached ``(k, v)`` of shape ``[valid_len, H, D]``."""
        if self.valid_len == 0 or self.max_window == 0:
            empty = self.k_ring.new_empty((0, self.num_heads, self.head_dim))
            return empty, empty
        k_buf = self.k_ring[layer_idx]
        v_buf = self.v_ring[layer_idx]
        if self.valid_len < self.max_window:
            return k_buf[: self.valid_len], v_buf[: self.valid_len]
        if self.write_ptr == 0:
            return k_buf, v_buf
        # Chronological order: [write_ptr .. max_window) followed by [0 .. write_ptr)
        k = torch.cat((k_buf[self.write_ptr :], k_buf[: self.write_ptr]), dim=0)
        v = torch.cat((v_buf[self.write_ptr :], v_buf[: self.write_ptr]), dim=0)
        return k, v

    def write_layer(self, layer_idx: int, k_new: Tensor, v_new: Tensor) -> None:
        """Append ``k_new``/``v_new`` (``[L, H, D]``) into ``layer_idx`` at the current cursor.

        Call ``commit(L)`` once after all layers have written their slices.
        """
        if self.max_window == 0 or k_new.size(0) == 0:
            return
        k_src = k_new.to(device=self.device, dtype=self.dtype)
        v_src = v_new.to(device=self.device, dtype=self.dtype)
        n = int(k_src.size(0))
        if n >= self.max_window:
            self.k_ring[layer_idx].copy_(k_src[-self.max_window :])
            self.v_ring[layer_idx].copy_(v_src[-self.max_window :])
            return
        first = min(n, self.max_window - self.write_ptr)
        self.k_ring[layer_idx, self.write_ptr : self.write_ptr + first].copy_(k_src[:first])
        self.v_ring[layer_idx, self.write_ptr : self.write_ptr + first].copy_(v_src[:first])
        rem = n - first
        if rem > 0:
            self.k_ring[layer_idx, :rem].copy_(k_src[first:])
            self.v_ring[layer_idx, :rem].copy_(v_src[first:])

    def commit(self, num_tokens: int) -> None:
        """Advance ring cursor after every layer wrote ``num_tokens`` entries."""
        n = int(num_tokens)
        if n <= 0:
            return
        self.position += n
        if self.max_window == 0:
            return
        if n >= self.max_window:
            self.valid_len = self.max_window
            self.write_ptr = 0
        else:
            self.valid_len = min(self.max_window, self.valid_len + n)
            self.write_ptr = (self.write_ptr + n) % self.max_window


def _is_hopper_cuda() -> bool:
    if not torch.cuda.is_available():
        return False
    major, _minor = torch.cuda.get_device_capability(0)
    return major == 9


def _load_flash_attn_varlen():
    try:
        if _is_hopper_cuda():
            try:
                from flash_attn_interface import flash_attn_varlen_func  # type: ignore

                return flash_attn_varlen_func, "flash_attn_interface"
            except (ImportError, OSError, RuntimeError):
                pass
        from flash_attn import flash_attn_varlen_func  # type: ignore

        return flash_attn_varlen_func, "flash_attn"
    except (ImportError, OSError, RuntimeError):
        return None, "sdpa"


_FLASH_ATTN_VARLEN_FN, _FLASH_ATTN_BACKEND = _load_flash_attn_varlen()


def active_audio_attention_backend(is_cuda: bool = True) -> str:
    """Return the active audio encoder attention backend name."""
    if os.environ.get("FISH_AUDIO_FORCE_SDPA", "").strip().lower() in {"1", "true", "yes"} or os.environ.get(
        "FISH_ATD_FORCE_SDPA", ""
    ).strip().lower() in {"1", "true", "yes"}:
        return "sdpa_forced"
    if not is_cuda or _FLASH_ATTN_VARLEN_FN is None:
        return "sdpa"
    return _FLASH_ATTN_BACKEND


def precompute_freqs_cis(seq_len: int, n_elem: int, base: float = 10000.0) -> Tensor:
    """Precompute RoPE cos/sin pairs stored in BF16 with shape ``[seq_len, n_elem // 2, 2]``."""
    freqs = 1.0 / (float(base) ** (torch.arange(0, n_elem, 2)[: (n_elem // 2)].float() / n_elem))
    t = torch.arange(seq_len, device=freqs.device)
    freqs = torch.outer(t, freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    cache = torch.stack([freqs_cis.real, freqs_cis.imag], dim=-1)
    return cache.to(dtype=torch.bfloat16)


def apply_rotary_emb(x: Tensor, freqs_cis: Tensor) -> Tensor:
    """Apply interleaved complex rotary embeddings in fp32 and cast back to ``x.dtype``."""
    xshaped = x.float().reshape(*x.shape[:-1], -1, 2)
    if freqs_cis.ndim == 3:
        freqs_cis = freqs_cis.view(1, xshaped.size(1), 1, xshaped.size(3), 2)
    else:
        freqs_cis = freqs_cis.unsqueeze(2)
    fc = freqs_cis.float()
    x_out2 = torch.stack(
        [
            xshaped[..., 0] * fc[..., 0] - xshaped[..., 1] * fc[..., 1],
            xshaped[..., 1] * fc[..., 0] + xshaped[..., 0] * fc[..., 1],
        ],
        dim=-1,
    )
    return x_out2.flatten(3).type_as(x)


def normalize_audio_attention_window(value: Any) -> AudioAttentionWindow:
    if value is None:
        return None
    if len(value) != 2:
        raise ValueError(f"attention_window_size must have 2 entries, got {value!r}")
    left, right = int(value[0]), int(value[1])
    if left < -1 or right < -1:
        raise ValueError(f"attention window entries must be >= -1, got {(left, right)!r}")
    if left == -1 and right == -1:
        return None
    return (left, right)


def audio_attention_window_for_layer(config: Any, layer_index: int) -> AudioAttentionWindow:
    first_val = getattr(config, "first_layer_attention_window_size", None)
    if layer_index == 0 and first_val is not None:
        return normalize_audio_attention_window(first_val)
    return normalize_audio_attention_window(getattr(config, "attention_window_size", None))


def pack_audio_blocks(
    input_features: Tensor,
    feature_lens: Tensor,
    *,
    n_window: int,
) -> AudioBlockBatch:
    """Slice concatenated mel frames ``[n_mels, total_frames]`` into ``2 * n_window`` CNN blocks."""
    aftercnn_lens = get_feat_extract_output_lengths(feature_lens)
    window = n_window * 2
    block_num = torch.div(feature_lens + window - 1, window, rounding_mode="floor")
    total_blocks = int(block_num.sum().item())

    segment_offsets = F.pad(feature_lens, (1, 0)).cumsum(0)[:-1]
    segment_ids = torch.repeat_interleave(torch.arange(feature_lens.numel(), device=feature_lens.device), block_num)
    block_offsets = torch.repeat_interleave(block_num.cumsum(0) - block_num, block_num)
    block_ids = torch.arange(total_blocks, device=feature_lens.device) - block_offsets
    block_lengths = torch.minimum(
        feature_lens[segment_ids] - block_ids * window,
        torch.full((total_blocks,), window, device=feature_lens.device),
    )

    pad_width = int(block_lengths.max().item())
    frame_positions = torch.arange(pad_width, device=feature_lens.device)
    valid_frames = frame_positions.unsqueeze(0) < block_lengths.unsqueeze(1)
    frame_indices = segment_offsets[segment_ids].unsqueeze(1) + block_ids.unsqueeze(1) * window + frame_positions
    frame_indices = torch.where(valid_frames, frame_indices, torch.zeros_like(frame_indices))
    padded_feature = input_features.T[frame_indices].masked_fill(~valid_frames.unsqueeze(-1), 0).transpose(1, 2)

    feature_lens_after_cnn = get_feat_extract_output_lengths(block_lengths)
    mask_positions = torch.arange(int(feature_lens_after_cnn.max().item()), device=padded_feature.device)
    padded_mask_after_cnn = mask_positions.unsqueeze(0) < feature_lens_after_cnn.unsqueeze(1)
    return AudioBlockBatch(
        aftercnn_lens=aftercnn_lens,
        block_lengths=block_lengths,
        padded_feature=padded_feature,
        padded_mask_after_cnn=padded_mask_after_cnn,
    )


def build_audio_attention_segments(
    aftercnn_lens: Tensor,
    padded_mask_after_cnn: Tensor,
    *,
    n_window: int,
    n_window_infer: int,
    attention_segment_mode: str = "sample",
) -> AudioAttentionSegments:
    """Build cumulative segment boundaries for packed varlen attention."""
    mode = attention_segment_mode or "block"
    if mode not in {"sample", "block"}:
        raise ValueError(f"attention_segment_mode must be 'sample' or 'block', got {mode!r}")

    if mode == "sample":
        lengths = [0] + [int(x) for x in aftercnn_lens.tolist()]
    else:
        window_aftercnn = padded_mask_after_cnn.shape[-1] * (n_window_infer // (n_window * 2))
        lengths = [0]
        for cnn_len in aftercnn_lens.tolist():
            lengths += [window_aftercnn] * (cnn_len // window_aftercnn)
            rem = cnn_len % window_aftercnn
            if rem != 0:
                lengths.append(rem)

    cu_seqlens = torch.tensor(lengths, device=aftercnn_lens.device).cumsum(-1, dtype=torch.int32).int()
    max_seqlen = max(lengths[1:]) if len(lengths) > 1 else 1
    return AudioAttentionSegments(cu_seqlens=cu_seqlens, max_seqlen=max_seqlen, lengths=lengths)


def _sdpa_varlen_attention(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    cu_seqlens: Tensor,
    window_size: AudioAttentionWindow,
    scale: float,
) -> Tensor:
    """Per-segment PyTorch SDPA matching FlashAttention sliding-window semantics."""
    outputs = []
    bounds = cu_seqlens.tolist()
    for start, end in zip(bounds[:-1], bounds[1:]):
        seg_len = end - start
        if seg_len == 0:
            continue
        q_s = q[start:end].transpose(0, 1).unsqueeze(0)  # (1, H, L, D)
        k_s = k[start:end].transpose(0, 1).unsqueeze(0)
        v_s = v[start:end].transpose(0, 1).unsqueeze(0)

        if window_size is None:
            out_s = F.scaled_dot_product_attention(q_s, k_s, v_s, attn_mask=None, is_causal=False, scale=scale)
        else:
            left, right = window_size
            if right == 0 and (left < 0 or left >= seg_len - 1):
                out_s = F.scaled_dot_product_attention(q_s, k_s, v_s, attn_mask=None, is_causal=True, scale=scale)
            else:
                idx = torch.arange(seg_len, device=q.device)
                mask = torch.ones((seg_len, seg_len), dtype=torch.bool, device=q.device)
                if left >= 0:
                    mask &= idx.unsqueeze(0) >= idx.unsqueeze(1) - left
                if right >= 0:
                    mask &= idx.unsqueeze(0) <= idx.unsqueeze(1) + right
                out_s = F.scaled_dot_product_attention(q_s, k_s, v_s, attn_mask=mask, is_causal=False, scale=scale)
        outputs.append(out_s.squeeze(0).transpose(0, 1))
    return torch.cat(outputs, dim=0)


def _sdpa_streaming_attention(
    q: Tensor,
    k_all: Tensor,
    v_all: Tensor,
    hist_len: int,
    window_size: AudioAttentionWindow,
    scale: float,
) -> Tensor:
    """Causal sliding-window SDPA for streaming chunk ``q`` against ``[history, new]``."""
    q_len = q.size(0)
    k_len = k_all.size(0)
    q_s = q.transpose(0, 1).unsqueeze(0)  # (1, H, L_q, D)
    k_s = k_all.transpose(0, 1).unsqueeze(0)  # (1, H, L_k, D)
    v_s = v_all.transpose(0, 1).unsqueeze(0)

    q_pos = torch.arange(hist_len, hist_len + q_len, device=q.device).unsqueeze(1)  # (L_q, 1)
    k_pos = torch.arange(k_len, device=q.device).unsqueeze(0)  # (1, L_k)
    mask = k_pos <= q_pos  # causal (right == 0)
    if window_size is not None:
        left, right = window_size
        if right != 0:
            raise ValueError(f"Streaming causal audio encoder requires right=0, got window_size={window_size!r}")
        if left >= 0:
            mask &= k_pos >= q_pos - left
    out_s = F.scaled_dot_product_attention(q_s, k_s, v_s, attn_mask=mask, is_causal=False, scale=scale)
    return out_s.squeeze(0).transpose(0, 1)


class FishCausalAudioAttention(nn.Module):
    """Multi-head packed varlen & streaming ring-KV attention with FlashAttention -> SDPA fallback."""

    def __init__(self, config: Any, layer_index: int | None = None) -> None:
        super().__init__()
        self.embed_dim = int(config.d_model)
        self.num_heads = int(config.encoder_attention_heads)
        self.head_dim = self.embed_dim // self.num_heads
        if self.head_dim * self.num_heads != self.embed_dim:
            raise ValueError(f"d_model ({self.embed_dim}) must be divisible by heads ({self.num_heads})")
        self.scaling = self.head_dim**-0.5
        self.k_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.v_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.q_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.out_proj = nn.Linear(self.embed_dim, self.embed_dim, bias=True)
        self.window_size = None if layer_index is None else audio_attention_window_for_layer(config, layer_index)

    def forward(
        self,
        hidden_states: Tensor,
        cumsum_lengths: Tensor,
        max_length: int,
        freqs_cis: Tensor | None = None,
    ) -> Tensor:
        seq_length = hidden_states.size(0)
        q = self.q_proj(hidden_states).reshape(seq_length, self.num_heads, self.head_dim)
        k = self.k_proj(hidden_states).reshape(seq_length, self.num_heads, self.head_dim)
        v = self.v_proj(hidden_states).reshape(seq_length, self.num_heads, self.head_dim)

        if freqs_cis is not None:
            q = apply_rotary_emb(q.unsqueeze(0), freqs_cis).squeeze(0)
            k = apply_rotary_emb(k.unsqueeze(0), freqs_cis).squeeze(0)

        backend = active_audio_attention_backend(is_cuda=q.is_cuda)
        if (
            backend in {"flash_attn_interface", "flash_attn"}
            and _FLASH_ATTN_VARLEN_FN is not None
            and q.dtype in (torch.float16, torch.bfloat16)
        ):
            fa_kwargs: dict[str, Any] = {}
            if self.window_size is not None:
                fa_kwargs["window_size"] = self.window_size
            attn_output = _FLASH_ATTN_VARLEN_FN(
                q=q,
                k=k,
                v=v,
                cu_seqlens_q=cumsum_lengths,
                cu_seqlens_k=cumsum_lengths,
                max_seqlen_q=max_length,
                max_seqlen_k=max_length,
                causal=False,
                **fa_kwargs,
            )
            if isinstance(attn_output, tuple):
                attn_output = attn_output[0]
        else:
            attn_output = _sdpa_varlen_attention(q, k, v, cumsum_lengths, self.window_size, self.scaling)

        attn_output = attn_output.reshape(seq_length, -1).contiguous()
        return self.out_proj(attn_output)

    def forward_streaming(
        self,
        hidden_states: Tensor,
        freqs_cis: Tensor | None,
        cache: StreamingAudioEncoderCache,
        layer_idx: int,
        *,
        advance_cache: bool = True,
    ) -> Tensor:
        seq_length = hidden_states.size(0)
        q = self.q_proj(hidden_states).reshape(seq_length, self.num_heads, self.head_dim)
        k = self.k_proj(hidden_states).reshape(seq_length, self.num_heads, self.head_dim)
        v = self.v_proj(hidden_states).reshape(seq_length, self.num_heads, self.head_dim)

        if freqs_cis is not None:
            q = apply_rotary_emb(q.unsqueeze(0), freqs_cis).squeeze(0)
            k = apply_rotary_emb(k.unsqueeze(0), freqs_cis).squeeze(0)

        k_hist, v_hist = cache.read_layer(layer_idx)
        hist_len = int(k_hist.size(0))
        if hist_len > 0:
            k_all = torch.cat((k_hist.to(device=k.device, dtype=k.dtype), k), dim=0)
            v_all = torch.cat((v_hist.to(device=v.device, dtype=v.dtype), v), dim=0)
        else:
            k_all = k
            v_all = v

        if advance_cache:
            cache.write_layer(layer_idx, k, v)

        attn_output = _sdpa_streaming_attention(q, k_all, v_all, hist_len, self.window_size, self.scaling)
        attn_output = attn_output.reshape(seq_length, -1).contiguous()
        return self.out_proj(attn_output)


class FishCausalAudioEncoderLayer(nn.Module):
    """Pre-norm Transformer encoder layer for packed & streaming causal audio representations."""

    def __init__(self, config: Any, layer_index: int | None = None) -> None:
        super().__init__()
        self.embed_dim = int(config.d_model)
        self.self_attn = FishCausalAudioAttention(config, layer_index)
        self.self_attn_layer_norm = nn.LayerNorm(self.embed_dim)
        self.activation_fn = nn.GELU()
        self.fc1 = nn.Linear(self.embed_dim, int(config.encoder_ffn_dim))
        self.fc2 = nn.Linear(int(config.encoder_ffn_dim), self.embed_dim)
        self.final_layer_norm = nn.LayerNorm(self.embed_dim)

    def _ffn(self, hidden_states: Tensor) -> Tensor:
        residual = hidden_states
        hidden_states = self.final_layer_norm(hidden_states)
        hidden_states = self.fc2(self.activation_fn(self.fc1(hidden_states)))
        hidden_states = residual + hidden_states
        if hidden_states.dtype == torch.float16:
            clamp_val = torch.finfo(hidden_states.dtype).max - 1000
            hidden_states = torch.clamp(hidden_states, min=-clamp_val, max=clamp_val)
        return hidden_states

    def forward(
        self,
        hidden_states: Tensor,
        cumsum_lengths: Tensor,
        max_length: int,
        freqs_cis: Tensor | None = None,
    ) -> Tensor:
        residual = hidden_states
        hidden_states = self.self_attn_layer_norm(hidden_states)
        hidden_states = self.self_attn(hidden_states, cumsum_lengths, max_length, freqs_cis)
        return self._ffn(residual + hidden_states)

    def forward_streaming(
        self,
        hidden_states: Tensor,
        freqs_cis: Tensor | None,
        cache: StreamingAudioEncoderCache,
        layer_idx: int,
        *,
        advance_cache: bool = True,
    ) -> Tensor:
        residual = hidden_states
        hidden_states = self.self_attn_layer_norm(hidden_states)
        hidden_states = self.self_attn.forward_streaming(
            hidden_states,
            freqs_cis,
            cache,
            layer_idx,
            advance_cache=advance_cache,
        )
        return self._ffn(residual + hidden_states)


class FishCausalAudioEncoder(nn.Module):
    """3-stage stride-2 Conv2d + 32-layer causal RoPE Transformer + 2-layer MLP projection."""

    def __init__(self, config: Any) -> None:
        super().__init__()
        self.config = config
        self.num_mel_bins = int(config.num_mel_bins)
        self.max_source_positions = int(config.max_source_positions)
        self.embed_scale = math.sqrt(int(config.d_model)) if bool(getattr(config, "scale_embedding", False)) else 1.0
        self.n_window = int(config.n_window)
        self.n_window_infer = int(config.n_window_infer)
        self.pe_mode = str(getattr(config, "pe_mode", "rope"))
        self.attention_segment_mode = str(getattr(config, "attention_segment_mode", "sample"))
        self.conv_block_limit = int(
            getattr(config, "conv_block_limit", None) or getattr(config, "conv_chunksize", 500) or 500
        )

        if self.n_window * 2 != 100:
            raise ValueError(f"n_window must be 50 (2*n_window=100), got {self.n_window}")

        self.num_heads = int(config.encoder_attention_heads)
        self.head_dim = int(config.d_model) // self.num_heads
        if self.pe_mode == "rope":
            self.register_buffer(
                "freqs_cis",
                precompute_freqs_cis(
                    self.max_source_positions,
                    self.head_dim,
                    base=float(getattr(config, "rope_base", 10000.0)),
                ),
                persistent=False,
            )

        ds = int(config.downsample_hidden_size)
        self.conv2d1 = nn.Conv2d(1, ds, 3, 2, padding=1)
        self.conv2d2 = nn.Conv2d(ds, ds, 3, 2, padding=1)
        self.conv2d3 = nn.Conv2d(ds, ds, 3, 2, padding=1)
        conv_out_dim = ds * ((((self.num_mel_bins + 1) // 2 + 1) // 2 + 1) // 2)
        self.conv_out = nn.Linear(conv_out_dim, int(config.d_model), bias=False)

        self.layers = nn.ModuleList(
            [FishCausalAudioEncoderLayer(config, layer_index=i) for i in range(int(config.encoder_layers))]
        )
        self.ln_post = nn.LayerNorm(int(config.d_model))

        proj_hidden = int(getattr(config, "proj_hidden_dim", None) or config.d_model)
        self.proj1 = nn.Linear(int(config.d_model), proj_hidden)
        self.act = nn.GELU()
        self.proj2 = nn.Linear(proj_hidden, int(config.output_dim))

    def _run_conv_blocks(self, input_features: Tensor, feature_lens: Tensor) -> tuple[Tensor, AudioBlockBatch]:
        blocks = pack_audio_blocks(input_features, feature_lens, n_window=self.n_window)
        padded_feature = blocks.padded_feature.unsqueeze(1)
        padded_embeds = []
        for block in padded_feature.split(self.conv_block_limit, dim=0):
            x = F.gelu(self.conv2d1(block))
            x = F.gelu(self.conv2d2(x))
            x = F.gelu(self.conv2d3(x))
            padded_embeds.append(x)
        padded_embed = torch.cat(padded_embeds, dim=0)

        b, c, f_dim, t_dim = padded_embed.size()
        padded_embed = self.conv_out(padded_embed.permute(0, 3, 1, 2).contiguous().view(b, t_dim, c * f_dim))
        hidden_states = padded_embed[blocks.padded_mask_after_cnn]
        return hidden_states, blocks

    def create_streaming_cache(
        self,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> StreamingAudioEncoderCache:
        """Allocate a fixed-capacity ring KV cache sized to the largest left attention window."""
        max_left = 0
        for layer in self.layers:
            win = layer.self_attn.window_size
            if win is None or win[0] < 0:
                max_left = self.max_source_positions
                break
            max_left = max(max_left, win[0])
        return StreamingAudioEncoderCache(
            num_layers=len(self.layers),
            max_window=max_left,
            num_heads=self.num_heads,
            head_dim=self.head_dim,
            device=self.conv2d1.weight.device if device is None else device,
            dtype=self.conv2d1.weight.dtype if dtype is None else dtype,
        )

    def forward(
        self,
        input_features: Tensor,
        feature_lens: Tensor,
        feature_masks: Tensor | None = None,
    ) -> Tensor:
        """Encode packed mel features ``[n_mels, total_frames]`` into ``[total_tokens, output_dim]``."""
        target_device = self.conv2d1.weight.device
        target_dtype = self.conv2d1.weight.dtype
        input_features = input_features.to(device=target_device, dtype=target_dtype)
        feature_lens = torch.as_tensor(feature_lens, dtype=torch.long, device=target_device)

        hidden_states, blocks = self._run_conv_blocks(input_features, feature_lens)
        segments = build_audio_attention_segments(
            blocks.aftercnn_lens,
            blocks.padded_mask_after_cnn,
            n_window=self.n_window,
            n_window_infer=self.n_window_infer,
            attention_segment_mode=self.attention_segment_mode,
        )
        freqs_cis = None
        if self.pe_mode == "rope":
            pos_ids = torch.cat([torch.arange(length) for length in segments.lengths[1:]]).to(hidden_states.device)
            freqs_cis = self.freqs_cis.to(hidden_states.device)[pos_ids]

        for layer in self.layers:
            hidden_states = layer(hidden_states, segments.cu_seqlens, segments.max_seqlen, freqs_cis)

        hidden_states = self.ln_post(hidden_states)
        hidden_states = self.proj2(self.act(self.proj1(hidden_states)))
        if feature_masks is not None:
            mask = feature_masks.to(device=hidden_states.device, dtype=torch.bool)
            if mask.numel() != hidden_states.shape[0]:
                raise ValueError(f"feature_masks ({mask.numel()}) != encoder rows ({hidden_states.shape[0]})")
            hidden_states = hidden_states[mask]
        return hidden_states

    def forward_streaming(
        self,
        input_features: Tensor,
        cache: StreamingAudioEncoderCache,
        *,
        advance_cache: bool = True,
    ) -> Tensor:
        """Encode one causal mel chunk ``[n_mels, frames]`` against ``cache``.

        For 100-frame-aligned blocks (Thinker's 1.0 s streaming cadence), successive
        calls with ``advance_cache=True`` are numerically equivalent to offline
        ``forward()`` over the concatenated clip. Passing ``advance_cache=False``
        encodes a sub-1 s eager-end tail without mutating ``cache`` so a ``C_floor``
        rollback needs zero encoder KV copies.
        """
        if input_features.ndim != 2 or input_features.shape[0] != self.num_mel_bins:
            raise ValueError(
                f"Expected mel chunk [n_mels={self.num_mel_bins}, frames], got {tuple(input_features.shape)}"
            )
        target_device = self.conv2d1.weight.device
        target_dtype = self.conv2d1.weight.dtype
        mel = input_features.to(device=target_device, dtype=target_dtype)
        orig_frames = int(mel.shape[1])
        window = self.n_window * 2
        # Match offline pack_audio_blocks padding: when a sub-window tail follows at least
        # one full 100-frame block, offline Conv2d pads the tail block with zeros to 100
        # frames (so Conv2d2/3 boundary frames see gelu(conv1_bias) rather than 0).
        if cache.position > 0 and orig_frames < window:
            padded_mel = F.pad(mel, (0, window - orig_frames), value=0.0)
            hidden_all, _ = self._run_conv_blocks(
                padded_mel, torch.tensor([window], dtype=torch.long, device=target_device)
            )
            num_tokens = int(get_feat_extract_output_lengths(orig_frames))
            hidden_states = hidden_all[:num_tokens]
        else:
            feature_lens = torch.tensor([orig_frames], dtype=torch.long, device=target_device)
            hidden_states, _ = self._run_conv_blocks(mel, feature_lens)
            num_tokens = int(hidden_states.size(0))
        if cache.position + num_tokens > self.max_source_positions:
            raise ValueError(
                f"Streaming audio position {cache.position + num_tokens} exceeds "
                f"max_source_positions={self.max_source_positions}"
            )

        freqs_cis = None
        if self.pe_mode == "rope":
            pos_ids = torch.arange(cache.position, cache.position + num_tokens, device=hidden_states.device)
            freqs_cis = self.freqs_cis.to(hidden_states.device)[pos_ids]

        for idx, layer in enumerate(self.layers):
            hidden_states = layer.forward_streaming(
                hidden_states,
                freqs_cis,
                cache,
                idx,
                advance_cache=advance_cache,
            )

        if advance_cache:
            cache.commit(num_tokens)

        hidden_states = self.ln_post(hidden_states)
        return self.proj2(self.act(self.proj1(hidden_states)))

    def forward_fixed_windows(self, mel_windows: Tensor) -> Tensor:
        """Graph-capturable (zero host-sync) forward for fixed-shape ``[B, n_mels, frames]``.

        Requires ``frames`` to be an exact multiple of ``2 * n_window`` (e.g. ATD's
        300-frame = 3 x 100-frame window). Avoids all ``.item()`` / ``.tolist()``
        syncs so the entire 32-layer encoder can be captured in a FULL CUDA Graph.
        """
        if mel_windows.ndim != 3 or mel_windows.shape[1] != self.num_mel_bins:
            raise ValueError(f"Expected [B, n_mels={self.num_mel_bins}, frames], got {tuple(mel_windows.shape)}")
        batch_size, n_mels, frames = mel_windows.shape
        window = self.n_window * 2
        if frames <= 0 or frames % window != 0:
            raise ValueError(f"frames={frames} must be a positive multiple of {window}")
        blocks_per_sample = frames // window
        per_block_tokens = int(get_feat_extract_output_lengths(window))  # 13
        seq_per_sample = blocks_per_sample * per_block_tokens  # 39 for 300 frames

        target_device = self.conv2d1.weight.device
        target_dtype = self.conv2d1.weight.dtype
        x = mel_windows.to(device=target_device, dtype=target_dtype)
        # [B, n_mels, blocks_per_sample, window] -> [B * blocks_per_sample, 1, n_mels, window]
        x = x.view(batch_size, n_mels, blocks_per_sample, window).permute(0, 2, 1, 3).contiguous()
        x = x.view(batch_size * blocks_per_sample, 1, n_mels, window)
        x = F.gelu(self.conv2d1(x))
        x = F.gelu(self.conv2d2(x))
        x = F.gelu(self.conv2d3(x))
        b_tot, c, f_dim, t_dim = x.shape
        hidden_states = self.conv_out(x.permute(0, 3, 1, 2).contiguous().view(b_tot, t_dim, c * f_dim)).reshape(
            batch_size * seq_per_sample, -1
        )

        cu_seqlens = torch.arange(
            0, (batch_size + 1) * seq_per_sample, seq_per_sample, device=target_device, dtype=torch.int32
        )
        freqs_cis = None
        if self.pe_mode == "rope":
            pos_ids = torch.arange(seq_per_sample, device=target_device).repeat(batch_size)
            freqs_cis = self.freqs_cis.to(target_device)[pos_ids]

        # Note: FlashAttention varlen is graph-safe with static cu_seqlens/max_seqlen.
        # For SDPA fallback (when FA is unavailable), loop statically over B using Python range.
        backend = active_audio_attention_backend(is_cuda=hidden_states.is_cuda)
        use_fa = (
            backend in {"flash_attn_interface", "flash_attn"}
            and _FLASH_ATTN_VARLEN_FN is not None
            and hidden_states.dtype in (torch.float16, torch.bfloat16)
        )
        if use_fa:
            for layer in self.layers:
                hidden_states = layer(hidden_states, cu_seqlens, seq_per_sample, freqs_cis)
        else:
            # Pure tensor SDPA over [B, H, seq_per_sample, D] (also 100% graph-capturable!).
            idx = torch.arange(seq_per_sample, device=target_device)
            for layer in self.layers:
                residual = hidden_states
                h_norm = layer.self_attn_layer_norm(hidden_states)
                attn = layer.self_attn
                q = attn.q_proj(h_norm).view(batch_size, seq_per_sample, attn.num_heads, attn.head_dim)
                k = attn.k_proj(h_norm).view(batch_size, seq_per_sample, attn.num_heads, attn.head_dim)
                v = attn.v_proj(h_norm).view(batch_size, seq_per_sample, attn.num_heads, attn.head_dim)
                if freqs_cis is not None:
                    fc = freqs_cis.view(batch_size, seq_per_sample, -1, 2)
                    q = apply_rotary_emb(q, fc)
                    k = apply_rotary_emb(k, fc)
                q_t = q.transpose(1, 2)
                k_t = k.transpose(1, 2)
                v_t = v.transpose(1, 2)
                if attn.window_size is None:
                    out = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=False, scale=attn.scaling)
                else:
                    left, right = attn.window_size
                    if right == 0 and (left < 0 or left >= seq_per_sample - 1):
                        out = F.scaled_dot_product_attention(q_t, k_t, v_t, is_causal=True, scale=attn.scaling)
                    else:
                        mask = torch.ones((seq_per_sample, seq_per_sample), dtype=torch.bool, device=target_device)
                        if left >= 0:
                            mask &= idx.unsqueeze(0) >= idx.unsqueeze(1) - left
                        if right >= 0:
                            mask &= idx.unsqueeze(0) <= idx.unsqueeze(1) + right
                        out = F.scaled_dot_product_attention(
                            q_t, k_t, v_t, attn_mask=mask, is_causal=False, scale=attn.scaling
                        )
                attn_out = attn.out_proj(out.transpose(1, 2).reshape(batch_size * seq_per_sample, -1))
                hidden_states = layer._ffn(residual + attn_out)

        hidden_states = self.ln_post(hidden_states)
        hidden_states = self.proj2(self.act(self.proj1(hidden_states)))
        return hidden_states.view(batch_size, seq_per_sample, -1)


__all__ = [
    "AudioAttentionSegments",
    "AudioBlockBatch",
    "FishCausalAudioAttention",
    "FishCausalAudioEncoder",
    "FishCausalAudioEncoderLayer",
    "StreamingAudioEncoderCache",
    "active_audio_attention_backend",
    "apply_rotary_emb",
    "audio_attention_window_for_layer",
    "build_audio_attention_segments",
    "normalize_audio_attention_window",
    "pack_audio_blocks",
    "precompute_freqs_cis",
]
