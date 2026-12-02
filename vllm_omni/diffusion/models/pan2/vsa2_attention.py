# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""FastPAN2's VSA2 joint attention, as an implementation override of the ``FASTVIDEO_VSA`` backend.

PAN 2 joins each block's attention as ``[video; text]``. Under Ulysses sequence parallelism the shared layer hands
this implementation every video row (followed by any sequence-parallel padding) and then the head-sliced text rows,
for the rank's heads; without it, the video rows and then the text rows. Either way the call carries the video's
latent grid and the trained VSA settings (``PAN2VSA2Layout``) and the compression gate of the video rows in its
metadata. VSA2 treats the text as its dense prefix (``vllm_omni/diffusion/attention/ops/vsa2.py``); padding rows come
back as zeros.

The ``auto`` provider runs FastVideo's fused ``vsa2_train`` kernels when ``load_fused_vsa2`` finds them, and the
portable torch router with the shared block-sparse providers otherwise; ``fastvideo`` requires the fused kernels, and
``triton``, ``cudnn`` or ``flashinfer`` force the portable path with that fine-branch provider.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

import torch
from vllm.logger import init_logger

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.backends.fastvideo_vsa import FastVideoVSAImpl, _get_gate_compress
from vllm_omni.diffusion.attention.ops.block_sparse import resolve_block_sparse_provider
from vllm_omni.diffusion.attention.ops.vsa2 import (
    VSA2_BLOCK_ROWS,
    load_fused_vsa2,
    vsa2_attention,
    vsa2_attention_fused,
)

logger = init_logger(__name__)

PAN2_VSA2_LAYOUT = "pan2_vsa2_layout"


@dataclass(frozen=True)
class PAN2VSA2Layout:
    """The joint ``[video; text]`` sequence of one attention call and the student's trained VSA2 settings."""

    video_grid: tuple[int, int, int]
    text_len: int
    sparsity: float
    first_time_tile: bool


class PAN2VSA2Impl(FastVideoVSAImpl):
    """Run FastPAN2's joint attention as VSA2 on the shared block-sparse providers; never falls back to dense."""

    _supports_tile64_provider = True

    def forward_cuda(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        """VSA2 over the call's video and text rows; rows between them (sequence-parallel padding) return zeros."""
        layout = attn_metadata.extra.get(PAN2_VSA2_LAYOUT) if attn_metadata is not None else None
        gate = _get_gate_compress(attn_metadata)
        if not isinstance(layout, PAN2VSA2Layout) or gate is None:
            raise ValueError("FastPAN2 VSA2 attention needs its PAN2VSA2Layout and compression gate metadata")
        num_video = math.prod(layout.video_grid)
        text_len = layout.text_len
        if text_len <= 0 or query.shape[1] < num_video + text_len or gate.shape[1] < num_video:
            raise ValueError(
                f"FastPAN2 VSA2 layout ({num_video} video + {text_len} text rows) does not fit query "
                f"{tuple(query.shape)} and gate {tuple(gate.shape)}"
            )
        fused_forward, provider = self._select_provider(query.device, query.dtype)
        if fused_forward is not None:
            video_out, text_out = vsa2_attention_fused(
                fused_forward,
                query[:, :num_video],
                key[:, :num_video],
                value[:, :num_video],
                gate[:, :num_video],
                query[:, -text_len:],
                key[:, -text_len:],
                value[:, -text_len:],
                video_grid=layout.video_grid,
                sparsity=layout.sparsity,
                first_time_tile=layout.first_time_tile,
            )
            return self._assemble(query, video_out, text_out, num_video, text_len)
        video_out, text_out = vsa2_attention(
            query[:, :num_video],
            key[:, :num_video],
            value[:, :num_video],
            gate[:, :num_video],
            query[:, -text_len:],
            key[:, -text_len:],
            value[:, -text_len:],
            video_grid=layout.video_grid,
            sparsity=layout.sparsity,
            first_time_tile=layout.first_time_tile,
            softmax_scale=self.softmax_scale,
            provider=provider,
            precision=self.precision,
        )
        return self._assemble(query, video_out, text_out, num_video, text_len)

    @torch.compiler.disable
    def _select_provider(
        self, device: torch.device, dtype: torch.dtype
    ) -> tuple[Callable[..., tuple[torch.Tensor, ...]] | None, str]:
        """The fused VSA2 forward, or None and the portable path's block-sparse provider; logged once.

        Runs eagerly, outside any compiled region, so the kernel probe and the log line are not traced.
        """
        fused_forward = load_fused_vsa2(device) if self.provider in ("auto", "fastvideo") else None
        if fused_forward is not None:
            logger.info_once("FastPAN2 VSA2 provider: FastVideo vsa2_train fused kernels")
            return fused_forward, "vsa2_train"
        if self.provider == "fastvideo":
            raise RuntimeError(
                "FastPAN2's FASTVIDEO_VSA provider 'fastvideo' needs FastVideo's vsa2_train kernels on an sm_100a / "
                "sm_103a GPU; set FASTVIDEO_VSA2_TRAIN_DIR, or use provider 'auto' or 'triton'."
            )
        provider = resolve_block_sparse_provider(
            self.provider, self.precision, device, dtype, self.head_size, block_size=VSA2_BLOCK_ROWS
        )
        logger.info_once("FastPAN2 VSA2 provider: portable router with block-sparse provider %s", provider)
        return None, provider

    @staticmethod
    def _assemble(
        query: torch.Tensor, video_out: torch.Tensor, text_out: torch.Tensor, num_video: int, text_len: int
    ) -> torch.Tensor:
        """The call's output rows: video, zero padding rows if any, then text."""
        if query.shape[1] == num_video + text_len:
            return torch.cat([video_out, text_out], dim=1)
        output = query.new_zeros(query.shape)
        output[:, :num_video] = video_out
        output[:, -text_len:] = text_out
        return output
