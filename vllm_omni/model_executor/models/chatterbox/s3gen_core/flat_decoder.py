# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CUDA execution mirror of the S3Gen flow, with flat transformer blocks.

Under ``torch.inference_mode``, autocast does not cache its weight casts, so an
FP32 flow converts its weights to BF16 again at every Euler step. The mirror
holds them in BF16 instead. It lives outside ``nn.Module._modules``, so the
decoder's FP32 ``state_dict()`` does not change, and the decoder drops it
whenever weights are loaded.

The flat blocks skip the diffusers block wrappers. Equal-length batches use
PyTorch SDPA without a mask. Mixed-length BF16 batches use vLLM's
FlashAttention varlen kernel, or masked SDPA when the GPU does not support it.
"""

from __future__ import annotations

import copy
from collections.abc import Callable
from functools import cache

import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm_omni.model_executor.models.chatterbox.s3gen_core.decoder import build_attn_mask
from vllm_omni.platforms import current_omni_platform


@cache
def _vllm_fa_varlen() -> tuple[Callable[..., torch.Tensor] | None, int]:
    """vLLM's FlashAttention varlen kernel (FA3 on Hopper, else FA2 on sm80+), or ``(None, 0)``."""
    if not torch.cuda.is_available():
        return None, 0
    try:
        from vllm.vllm_flash_attn import flash_attn_varlen_func
        from vllm.vllm_flash_attn.flash_attn_interface import is_fa_version_supported
    except ImportError:
        return None, 0
    for version in (3, 2):
        if is_fa_version_supported(version):
            return flash_attn_varlen_func, version
    return None, 0


def _build_2seg_cu_seqlens(mask: torch.Tensor) -> torch.Tensor:
    """Build ``(2B + 1,)`` int32 ``cu_seqlens`` splitting each row into ``[valid, pad]`` segments.

    Keeping the dense ``(B * T, H, D)`` layout avoids packing and unpacking
    around the U-Net's convolutions while isolating valid frames from
    right-padding in FA varlen.

    Args:
        mask: Frame mask, shape (B, 1, T).

    Returns:
        Shape (2B + 1,): the start of every row's valid frames, its padding
        and the end, as offsets into the flattened ``B * T`` frames.
    """
    bsz, _, seq_len = mask.shape
    valid = mask[:, 0, :].sum(dim=-1, dtype=torch.int32)
    starts = torch.arange(bsz, device=mask.device, dtype=torch.int32) * seq_len
    cu = torch.zeros(2 * bsz + 1, device=mask.device, dtype=torch.int32)
    cu[1::2] = starts + valid
    cu[2::2] = starts + seq_len
    return cu


class FlatTransformerBlock(nn.Module):
    """Flat forward for diffusers ``BasicTransformerBlock`` in S3Gen.

    Shares the source block's modules and dispatches directly to vLLM FA varlen
    (for mixed-length batches) or PyTorch SDPA (for unmasked equal-length
    batches or non-FA fallback).

    Args:
        tb: The diffusers block whose modules this block calls.
        fa_varlen: vLLM's FlashAttention varlen function, or None for SDPA only.
        fa_version: The FlashAttention version ``fa_varlen`` runs.
    """

    def __init__(
        self,
        tb: nn.Module,
        fa_varlen: Callable[..., torch.Tensor] | None = None,
        fa_version: int = 2,
    ) -> None:
        super().__init__()
        self.norm1 = tb.norm1
        self.norm3 = tb.norm3
        attn = tb.attn1
        self.heads: int = attn.heads
        self.head_dim: int = attn.inner_dim // attn.heads
        self.fa_varlen = fa_varlen
        self.fa_version = fa_version
        self.to_q, self.to_k, self.to_v = attn.to_q, attn.to_k, attn.to_v
        self.to_out_proj = attn.to_out[0]
        self.ff_proj = tb.ff.net[0].proj
        self.ff_approximate: str = tb.ff.net[0].approximate
        self.ff_out = tb.ff.net[2]

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: torch.Tensor | None,
        cu_seqlens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Self-attention and feed-forward over ``x``.

        Args:
            x: The hidden states, shape (B, T, C).
            attn_mask: Additive SDPA mask, shape (B, 1, 1, T), or None.
            cu_seqlens: Segment offsets from ``_build_2seg_cu_seqlens``. When
                given and varlen is available, attention runs per segment.

        Returns:
            The new hidden states, shape (B, T, C).
        """
        h = self.norm1(x)
        bsz, seq_len, _ = h.shape
        q, k, v = self.to_q(h), self.to_k(h), self.to_v(h)
        if cu_seqlens is not None and self.fa_varlen is not None:
            q, k, v = (a.view(bsz * seq_len, self.heads, self.head_dim) for a in (q, k, v))
            out = self.fa_varlen(
                q,
                k,
                v,
                max_seqlen_q=seq_len,
                cu_seqlens_q=cu_seqlens,
                max_seqlen_k=seq_len,
                cu_seqlens_k=cu_seqlens,
                causal=False,
                fa_version=self.fa_version,
            ).reshape(bsz, seq_len, -1)
        else:
            q, k, v = (a.view(bsz, seq_len, self.heads, self.head_dim) for a in (q, k, v))
            out = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=attn_mask
            )
            out = out.transpose(1, 2).reshape(bsz, seq_len, -1)
        x = x + self.to_out_proj(out)
        x = x + self.ff_out(F.gelu(self.ff_proj(self.norm3(x)), approximate=self.ff_approximate))
        return x


class FlatConditionalDecoder(nn.Module):
    """Runs a ``ConditionalDecoder`` mirror with flat transformer blocks.

    Args:
        estimator: The mirror's ``ConditionalDecoder``. Varlen is used only
            when its weights are in half precision.
    """

    def __init__(self, estimator: nn.Module) -> None:
        super().__init__()
        self.est = estimator
        if estimator.dtype in (torch.float16, torch.bfloat16):
            self.fa_varlen, self.fa_version = _vllm_fa_varlen()
        else:
            self.fa_varlen, self.fa_version = None, 0
        self.down_tbs = nn.ModuleList(
            [
                nn.ModuleList([FlatTransformerBlock(tb, self.fa_varlen, self.fa_version) for tb in tbs])
                for _, tbs, _ in estimator.down_blocks
            ]
        )
        self.mid_tbs = nn.ModuleList(
            [
                nn.ModuleList([FlatTransformerBlock(tb, self.fa_varlen, self.fa_version) for tb in tbs])
                for _, tbs in estimator.mid_blocks
            ]
        )
        self.up_tbs = nn.ModuleList(
            [
                nn.ModuleList([FlatTransformerBlock(tb, self.fa_varlen, self.fa_version) for tb in tbs])
                for _, tbs, _ in estimator.up_blocks
            ]
        )

    @property
    def dtype(self) -> torch.dtype:
        """The estimator's parameter dtype, which the solvers cast their inputs to."""
        return self.est.dtype

    @property
    def uses_fa_varlen(self) -> bool:
        """Whether mixed-length half-precision batches run on FA varlen."""
        return self.fa_varlen is not None

    def attention_inputs(self, mask: torch.Tensor | None, dtype: torch.dtype) -> dict[str, torch.Tensor | None]:
        """The attention arguments of ``forward`` for a frame mask, which the solvers build once per call.

        Args:
            mask: Frame mask, shape (B, 1, T), or None when every frame is valid.
            dtype: The dtype of the estimator's inputs.

        Returns:
            ``cu_seqlens`` for a mixed-length half-precision batch on varlen,
            otherwise ``attn_mask``, the additive bias of ``mask``.
        """
        if mask is not None and self.fa_varlen is not None and dtype in (torch.float16, torch.bfloat16):
            return {"attn_mask": None, "cu_seqlens": _build_2seg_cu_seqlens(mask)}
        return {"attn_mask": build_attn_mask(mask, dtype), "cu_seqlens": None}

    @torch.inference_mode()
    def warm_up_varlen(self) -> None:
        """Run one block on a two-frame padded row so the varlen kernel is loaded before serving.

        On sm_12x the FA2 kernels are compiled from PTX at first use. Without a
        warm CUDA compute cache, that compilation would otherwise stall the
        first mixed-length batch.
        """
        if not self.uses_fa_varlen:
            return
        block = self.mid_tbs[0][0]
        weight = block.to_q.weight
        mask = weight.new_tensor([[[1.0, 0.0]]])
        block(weight.new_zeros(1, 2, weight.shape[1]), None, _build_2seg_cu_seqlens(mask))
        current_omni_platform.synchronize()

    def forward(
        self,
        x: torch.Tensor,
        mask: torch.Tensor | None,
        mu: torch.Tensor,
        t: torch.Tensor,
        spks: torch.Tensor | None = None,
        cond: torch.Tensor | None = None,
        r: torch.Tensor | None = None,
        attn_mask: torch.Tensor | None = None,
        cu_seqlens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Predict the velocity of ``x``, as ``ConditionalDecoder.forward`` does.

        Args:
            x: Noisy mel sample, shape (B, 80, T).
            mask: Frame mask, shape (B, 1, T), or None when every frame is valid.
            mu: Encoder output, shape (B, 80, T).
            t: Diffusion time, shape (B,).
            spks: Speaker embedding, shape (B, spk_emb_dim), or None.
            cond: Conditioning mel, shape (B, 80, T), or None.
            r: End time for meanflow, shape (1,), or None.
            attn_mask: The additive bias of ``mask``, from ``attention_inputs``.
            cu_seqlens: The varlen segment offsets of ``mask``, from
                ``attention_inputs``. Both are built from ``mask`` when neither
                is given.

        Returns:
            The predicted velocity, shape (B, 80, T).
        """
        est = self.est
        t = est.time_embeddings(t).to(est.dtype)
        t = est.time_mlp(t)
        if est.meanflow:
            r = est.time_embeddings(r).to(est.dtype)
            r = est.time_mlp(r)
            t = est.time_embed_mixer(torch.cat([t, r], dim=1))

        parts = [x, mu]
        if spks is not None:
            parts.append(spks.unsqueeze(-1).expand(-1, -1, x.shape[-1]))
        if cond is not None:
            parts.append(cond)
        x = torch.cat(parts, dim=1)

        if mask is not None and attn_mask is None and cu_seqlens is None:
            attention = self.attention_inputs(mask, x.dtype)
            attn_mask, cu_seqlens = attention["attn_mask"], attention["cu_seqlens"]
        if attn_mask is not None and attn_mask.ndim == 3:
            attn_mask = attn_mask.unsqueeze(1)

        hiddens: list[torch.Tensor] = []
        for idx, (resnet, _, downsample) in enumerate(est.down_blocks):
            x = resnet(x, mask, t)
            x = x.transpose(1, 2).contiguous()
            for tb in self.down_tbs[idx]:
                x = tb(x, attn_mask, cu_seqlens)
            x = x.transpose(1, 2).contiguous()
            hiddens.append(x)
            x = downsample(x if mask is None else x * mask)

        for idx, (resnet, _) in enumerate(est.mid_blocks):
            x = resnet(x, mask, t)
            x = x.transpose(1, 2).contiguous()
            for tb in self.mid_tbs[idx]:
                x = tb(x, attn_mask, cu_seqlens)
            x = x.transpose(1, 2).contiguous()

        for idx, (resnet, _, upsample) in enumerate(est.up_blocks):
            skip = hiddens.pop()
            x = torch.cat([x[:, :, : skip.shape[-1]], skip], dim=1)
            x = resnet(x, mask, t)
            x = x.transpose(1, 2).contiguous()
            for tb in self.up_tbs[idx]:
                x = tb(x, attn_mask, cu_seqlens)
            x = x.transpose(1, 2).contiguous()
            x = upsample(x if mask is None else x * mask)

        x = est.final_block(x, mask)
        output = est.final_proj(x if mask is None else x * mask)
        return output if mask is None else output * mask


class FlowMirror:
    """The flow in its execution dtype, for one ``S3GenDecoder`` on CUDA.

    With ``flow_dtype: bfloat16`` this is a BF16 copy and the FP32 parameters
    stay untouched. With ``float32`` it is the flow itself. The copy casts each
    floating-point tensor as it goes, so no second FP32 flow is allocated.

    Args:
        flow: The loaded flow.
        flow_dtype: The config's ``flow_dtype``.
    """

    def __init__(self, flow: nn.Module, flow_dtype: str) -> None:
        self.device = flow.input_embedding.weight.device
        self.dtype = self.execution_dtype(flow_dtype)
        if self.dtype == torch.bfloat16:
            memo: dict[int, object] = {}
            for t in (*flow.parameters(), *flow.buffers()):
                if t.is_floating_point():
                    cast = t.detach().to(torch.bfloat16)
                    memo[id(t)] = nn.Parameter(cast, requires_grad=False) if isinstance(t, nn.Parameter) else cast
            self.flow = copy.deepcopy(flow, memo).eval()
        else:
            self.flow = flow
        self.estimator = FlatConditionalDecoder(self.flow.decoder.estimator)

    @staticmethod
    def execution_dtype(flow_dtype: str) -> torch.dtype:
        """The dtype the flow runs in for the config's ``flow_dtype``."""
        return torch.bfloat16 if flow_dtype == "bfloat16" else torch.float32

    def fits(self, flow: nn.Module, flow_dtype: str) -> bool:
        """Whether this mirror serves ``flow`` in ``flow_dtype``: same device and execution dtype."""
        return self.device == flow.input_embedding.weight.device and self.dtype == self.execution_dtype(flow_dtype)

    @torch.no_grad()
    def refill(self, flow: nn.Module) -> None:
        """Copy ``flow``'s current weights into the mirror in place.

        Every mirror tensor keeps its address, so CUDA graphs captured on the
        mirror stay valid. A float32 mirror is ``flow`` itself and needs no
        copy.

        Args:
            flow: The flow this mirror was built from, holding new weights.
        """
        if self.flow is flow:
            return
        mirror = dict(self.flow.named_parameters())
        mirror.update(self.flow.named_buffers())
        for name, tensor in (*flow.named_parameters(), *flow.named_buffers()):
            mirror[name].copy_(tensor)
