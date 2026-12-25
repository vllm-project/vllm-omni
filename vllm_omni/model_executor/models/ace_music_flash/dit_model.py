# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""FlowText2Music DiT backbone for ACE-Music-V1-Flash with invariant hoisting.

Key optimizations over upstream ``dit_model.py`` (mathematically identical):
  1. Hoist all step-invariant projections (``src_proj``, ``mask_embed``, ``time_embed``,
     ``music_token_embed + proj``, ``prompt_proj``, ``lyric_proj``, ``positions``,
     ``reverse``) out of the 16-step ODE loop via :meth:`prepare_window`.
  2. Algebraically fold ``proj_in @ target_proj`` (128->2048->2048) and
     ``flow_head @ proj_out`` (2048->2048->128) into single GEMMs (no activation between
     them), saving 2 full-sequence 2048x2048 GEMMs on every ODE step.
  3. Eliminate the two ``.item()`` CPU-GPU syncs and ``torch.bucketize`` scatter/gather
     inside ``pack_per_sample_flat_audio_optional_t`` / ``extract_audio_segments_flat``
     with direct contiguous buffer placement, enabling ``torch.compile`` & CUDA graphs.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F


class TimestepEmbedding(nn.Module):
    def __init__(self, hidden_dim: int, frequency_embedding_size: int = 256) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_dim, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size
        half = frequency_embedding_size // 2
        freqs = torch.exp(
            -torch.log(torch.tensor(10000.0, device="cpu"))
            * torch.arange(start=0, end=half, dtype=torch.float32, device="cpu")
            / half
        )
        self.register_buffer("freqs", freqs, persistent=False)

    def forward(self, t: Tensor) -> Tensor:
        original_shape = t.shape
        t_flat = t.reshape(-1).float()
        freqs = self.freqs.to(device=t_flat.device)
        args = t_flat[:, None] * freqs[None]
        t_freq = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        t_freq = t_freq.to(dtype=self.mlp[0].weight.dtype)
        t_emb = self.mlp(t_freq)
        return t_emb.reshape(*original_shape, -1)


@dataclass(frozen=True)
class PreparedDiTWindow:
    """Step-invariant tensors computed once per streaming window before the 16-step ODE."""

    prefix_tokens: Tensor  # [1, L_prefix, H] = [prompt_h, lyric_h, vocal]
    static_audio_bias: Tensor  # [L_audio, H]
    positions: tuple[Tensor, Tensor]
    reverse: Tensor  # [total_len]
    audio_start: int
    total_len: int


class FlowText2Music(nn.Module):
    """In-context timestep, final-norm, patch-1 FlowText2Music DiT."""

    def __init__(self, hidden: int, text_width: int, state: dict[str, Tensor]) -> None:
        super().__init__()
        self.hidden = hidden
        self.target_proj = nn.Linear(128, hidden)
        self.src_proj = nn.Linear(128, hidden)
        self.proj_in = nn.Conv1d(4 * hidden, hidden, 1)
        self.proj_out = nn.ConvTranspose1d(hidden, hidden, 1)
        self.prompt_proj = nn.Linear(text_width, hidden)
        self.lyric_proj = nn.Linear(text_width, hidden)
        self.flow_head = nn.Linear(hidden, 128)
        self.t_embed = TimestepEmbedding(hidden)
        self.embeddings = nn.Module()
        for name in ("mask_embed", "time_embed", "ace_music_token_embed"):
            size, width = state[f"embeddings.{name}.weight"].shape
            setattr(self.embeddings, name, nn.Embedding(size, width))
        music_width = self.embeddings.ace_music_token_embed.embedding_dim
        self.embeddings.ace_music_token_proj = nn.Linear(music_width, hidden, bias=False)
        self.vocal_ref_encoder = nn.Module()
        self.vocal_ref_encoder.null_token = nn.Parameter(torch.empty(1, 1, hidden))
        self.transformer: nn.Module = nn.Identity()

        # Fused linear projections populated once weights are loaded onto device.
        self._fused_ready = False
        self.register_buffer("_w_target_fused", torch.empty(0, device="cpu"), persistent=False)
        self.register_buffer("_b_target_fused", torch.empty(0, device="cpu"), persistent=False)
        self.register_buffer("_w_out_fused", torch.empty(0, device="cpu"), persistent=False)
        self.register_buffer("_b_out_fused", torch.empty(0, device="cpu"), persistent=False)

    def build_fused_projections(self) -> None:
        """Fold ``proj_in[:, :H] @ target_proj`` and ``flow_head @ proj_out`` in fp32 then cast."""
        dtype = self.proj_in.weight.dtype
        w_in = self.proj_in.weight[:, :, 0].float()  # [H, 4H]
        w_in_target = w_in[:, : self.hidden]  # [H, H]
        w_tgt = self.target_proj.weight.float()  # [H, 128]
        b_tgt = self.target_proj.bias.float()  # [H]
        self._w_target_fused = (w_in_target @ w_tgt).to(dtype).contiguous()
        self._b_target_fused = (w_in_target @ b_tgt).to(dtype).contiguous()

        w_out = self.proj_out.weight[:, :, 0].T.float()  # [H, H]
        b_out = self.proj_out.bias.float()  # [H]
        w_fh = self.flow_head.weight.float()  # [128, H]
        b_fh = self.flow_head.bias.float()  # [128]
        self._w_out_fused = (w_fh @ w_out).to(dtype).contiguous()
        self._b_out_fused = (w_fh @ b_out + b_fh).to(dtype).contiguous()
        self._fused_ready = True

    @torch.inference_mode()
    def prepare_window(
        self,
        source: Tensor,
        chunk_mask: Tensor,
        music_tokens: Tensor,
        prompt: Tensor,
        lyric: Tensor,
    ) -> PreparedDiTWindow:
        """Precompute all step-invariant embeddings and rotary positions once per window."""
        if not self._fused_ready:
            self.build_fused_projections()

        dtype = self.proj_in.weight.dtype
        length = int(source.shape[0])
        device = source.device
        pos = torch.arange(length, device=device)
        table = self.embeddings.time_embed
        marks = torch.where(pos % 5 == 0, (pos // 5 + 1).clamp_max(table.num_embeddings - 1), 0)

        src_emb = self.src_proj(source.to(dtype))
        mask_emb = self.embeddings.mask_embed(chunk_mask)
        time_emb = table(marks)
        static_3d = torch.cat((src_emb, mask_emb, time_emb), dim=-1)  # [L, 3H]
        w_in_rest = self.proj_in.weight[:, self.hidden :, 0]  # [H, 3H]
        music_h = self.embeddings.ace_music_token_proj(self.embeddings.ace_music_token_embed(music_tokens))
        static_audio_bias = (
            F.linear(static_3d, w_in_rest, self.proj_in.bias) + self._b_target_fused + music_h
        ).contiguous()

        prompt_h = self.prompt_proj(prompt)
        lyric_h = self.lyric_proj(lyric)
        vocal = self.vocal_ref_encoder.null_token.to(prompt_h.dtype)
        prefix_tokens = torch.cat((prompt_h, lyric_h, vocal), dim=1).contiguous()  # [1, P+L+1, H]

        audio_start = int(prefix_tokens.shape[1]) + 1  # +1 for timestep token
        total_len = audio_start + length
        positions = self.transformer.positions(total_len, prefix_tokens.dtype)
        reverse = torch.arange(total_len - 1, -1, -1, device=device, dtype=torch.long)

        return PreparedDiTWindow(
            prefix_tokens=prefix_tokens,
            static_audio_bias=static_audio_bias,
            positions=positions,
            reverse=reverse,
            audio_start=audio_start,
            total_len=total_len,
        )

    def forward_step(
        self,
        value: Tensor,
        time: Tensor,
        prefix_tokens: Tensor,
        static_audio_bias: Tensor,
        cos: Tensor,
        sin: Tensor,
        reverse: Tensor,
        audio_start: int | None = None,
    ) -> Tensor:
        """Graph-capturable single ODE step forward (zero CPU-GPU sync, SymInt dynamic prefix)."""
        if audio_start is None:
            audio_start = prefix_tokens.shape[1] + 1
        dtype = self._w_target_fused.dtype
        audio_h = F.linear(value.to(dtype), self._w_target_fused) + static_audio_bias
        time_h = self.t_embed(time).unsqueeze(1)  # [1, 1, H]
        packed = torch.cat((prefix_tokens, time_h, audio_h.unsqueeze(0)), dim=1)
        hidden = self.transformer(packed, (cos, sin), reverse=reverse, audio_start=audio_start)
        audio_out = hidden[0, audio_start:]
        return F.linear(audio_out, self._w_out_fused, self._b_out_fused)

    def forward(
        self,
        value: Tensor,
        source: Tensor,
        chunk_mask: Tensor,
        music_tokens: Tensor,
        time: Tensor,
        prompt: Tensor,
        lyric: Tensor,
    ) -> Tensor:
        """Unprepared fallback forward matching upstream signature."""
        prepared = self.prepare_window(source, chunk_mask, music_tokens, prompt, lyric)
        cos, sin = prepared.positions
        return self.forward_step(
            value,
            time,
            prepared.prefix_tokens,
            prepared.static_audio_bias,
            cos,
            sin,
            prepared.reverse,
            prepared.audio_start,
        )


__all__ = ["FlowText2Music", "PreparedDiTWindow", "TimestepEmbedding"]
