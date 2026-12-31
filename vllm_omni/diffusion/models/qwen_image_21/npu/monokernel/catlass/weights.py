# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Map a Qwen-Image-2.1 block to the packed projection and norm weights."""

from typing import NamedTuple

import torch

from vllm_omni.platforms.npu.monokernel import pack_zn


class BlockWeights(NamedTuple):
    qkv: torch.Tensor
    out: torch.Tensor
    gate: torch.Tensor
    up: torch.Tensor
    down: torch.Tensor
    norm_q: torch.Tensor
    norm_k: torch.Tensor

    @torch.no_grad()
    def pack(self) -> "BlockWeights":
        """Prepare CATLASS zN panels once, after the last weight update."""
        if any(w.dtype != torch.bfloat16 or w.device.type != "npu" for w in self):
            raise ValueError("expected BF16 projection and norm weights on NPU")
        return BlockWeights(*(pack_zn(w) for w in self[:5]), self.norm_q, self.norm_k)

    @classmethod
    def from_block(cls, block) -> "BlockWeights":
        """Read the loaded BF16 projections of an unwrapped TP1 block."""
        attn, mlp = block.attn, block.img_mlp
        for norm in (block.img_norm1, block.img_norm2, attn.norm_q, attn.norm_k):
            if norm.eps != 1e-6 or norm.bias is not None:
                raise ValueError("expected bias-free norms with eps=1e-6")
        return cls(
            attn.to_qkv.weight,
            attn.to_out.weight,
            mlp.gate_layer.weight,
            mlp.proj.weight,
            mlp.out.weight,
            attn.norm_q.weight,
            attn.norm_k.weight,
        )
