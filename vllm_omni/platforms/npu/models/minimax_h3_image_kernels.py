# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend DiT kernels and weight preparation for MiniMax-H3-Image."""

import torch
from torch import nn

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.backends.sdpa import SDPAImpl
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import MiniMaxH3Attention

_FRACTAL_NZ = 29


class _MiniMaxH3ImageNPUSDPA(SDPAImpl):
    def forward_npu(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        if (
            attn_metadata is None
            or (padding := attn_metadata.packed_padding) is None
            or self.causal
            or attn_metadata.attn_mask is not None
            or query.dtype != torch.bfloat16
            or query.shape[0] != 1
            or query.shape[2:] != key.shape[2:]
            or key.shape != value.shape
            or not 4096 <= query.shape[1] <= 8192
        ):
            return super().forward_npu(query, key, value, attn_metadata)
        import torch_npu

        return torch_npu.npu_fusion_attention(
            query,
            key[:, : padding.kv_length],
            value[:, : padding.kv_length],
            head_num=query.shape[2],
            input_layout="BSND",
            scale=self.softmax_scale,
            keep_prob=1.0,
            inner_precise=0,
            sparse_mode=0,
        )[0]


class MiniMaxH3ImageNPUAttention(MiniMaxH3Attention):
    attention_impl_overrides = {"SDPA": _MiniMaxH3ImageNPUSDPA}


@torch.no_grad()
def prepare_image_dit_weights(blocks: nn.ModuleList) -> None:
    import torch_npu

    previous = torch_npu._C._npu_getOption("ALLOW_INTERNAL_FORMAT") != b"disable"
    if not previous:
        torch.npu.config.allow_internal_format = True
    try:
        for block in blocks:
            for projection in (block.attn.qkv_proj, block.mlp.fc1, block.mlp.fc2):
                weight = projection.weight
                if weight.dtype != torch.bfloat16 or weight.device.type != "npu":
                    raise ValueError("Ascend NZ layout requires resident BF16 DiT projection weights")
                if torch_npu.get_npu_format(weight) == _FRACTAL_NZ:
                    continue
                weight.data = torch_npu.npu_format_cast(weight.detach(), _FRACTAL_NZ)
                if torch_npu.get_npu_format(weight) != _FRACTAL_NZ:
                    raise RuntimeError("Could not prepare the DiT projection in FRACTAL_NZ")
    finally:
        if not previous:
            torch.npu.config.allow_internal_format = False
