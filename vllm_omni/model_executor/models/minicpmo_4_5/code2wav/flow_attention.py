# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import math
from typing import Any

import torch

try:
    from cosyvoice2.transformer.attention import RelPositionMultiHeadedAttention
except ImportError:
    from stepaudio2.cosyvoice2.transformer.attention import RelPositionMultiHeadedAttention
from torch import nn
from torch.nn import functional as F

from .dit_fused import _cached, _linear_nn_fp32

_REL_SHIFT_KERNEL: Any = None


def _get_flow_rel_shift_kernel() -> Any:
    global _REL_SHIFT_KERNEL
    if _REL_SHIFT_KERNEL is not None:
        return None if _REL_SHIFT_KERNEL is False else _REL_SHIFT_KERNEL
    if torch.version.hip is not None:
        _REL_SHIFT_KERNEL = False
        return None
    try:
        from vllm.triton_utils import tl, triton
    except Exception:
        _REL_SHIFT_KERNEL = False
        return None

    @triton.jit
    def _flow_rel_shift_scale_mask_kernel(
        pos_ptr,
        mask_ptr,
        out_ptr,
        heads,
        nq,
        nk,
        sp_b,
        sp_h,
        sp_q,
        sm_b,
        sm_q,
        sm_k,
        so_b,
        so_h,
        so_q,
        inv_sqrt_d,
        has_mask: tl.constexpr,
        block_k: tl.constexpr,
    ):
        bh = tl.program_id(0)
        q = tl.program_id(1)
        b = bh // heads
        h = bh % heads
        k_offs = tl.arange(0, block_k)
        km = k_offs < nk
        src_col = k_offs + (nq - 1 - q)
        pos_idx = b.to(tl.int64) * sp_b + h.to(tl.int64) * sp_h + q.to(tl.int64) * sp_q + src_col.to(tl.int64)
        val = tl.load(pos_ptr + pos_idx, mask=km, other=0.0) * inv_sqrt_d
        if has_mask:
            m_idx = b.to(tl.int64) * sm_b + q.to(tl.int64) * sm_q + k_offs.to(tl.int64) * sm_k
            m = tl.load(mask_ptr + m_idx, mask=km, other=0)
            val = tl.where(m != 0, val, -float("inf"))
        out_idx = b.to(tl.int64) * so_b + h.to(tl.int64) * so_h + q.to(tl.int64) * so_q + k_offs.to(tl.int64)
        tl.store(out_ptr + out_idx, val, mask=km)

    _REL_SHIFT_KERNEL = _flow_rel_shift_scale_mask_kernel
    return _REL_SHIFT_KERNEL


def _has_hooks_or_parametrizations(module: nn.Module) -> bool:
    return bool(
        getattr(module, "_forward_pre_hooks", None)
        or getattr(module, "_forward_hooks", None)
        or getattr(module, "parametrizations", None)
    )


class CudaFlowSelfAttention(RelPositionMultiHeadedAttention):
    _history_out_supported = True

    def __init__(self, source: RelPositionMultiHeadedAttention):
        nn.Module.__init__(self)
        self.h, self.d_k = source.h, source.d_k
        self.linear_q, self.linear_k, self.linear_v = source.linear_q, source.linear_k, source.linear_v
        self.linear_out, self.linear_pos = source.linear_out, source.linear_pos
        self.pos_bias_u, self.pos_bias_v = source.pos_bias_u, source.pos_bias_v
        self.dropout = source.dropout
        self._history_out: torch.Tensor | None = None
        self.train(source.training)

    def _forward_fp32_batched(self, query, mask, pos_emb, cache, weights, biases):
        batch, width, channels = query.shape
        weight_t, bias = _cached(
            self,
            "_packed_flow_qkv_fp32_t",
            (*weights, *biases),
            lambda: (
                torch.cat(weights, dim=0).detach().t().contiguous(),
                torch.cat(biases, dim=0).detach().contiguous(),
            ),
        )
        qkv = torch.addmm(bias, query.reshape(-1, channels), weight_t).view(batch, width, 3, self.h, self.d_k)
        q, k, v = qkv.unbind(2)
        new_kv = torch.cat((k, v), dim=-1).transpose(1, 2)
        history_out = self._history_out
        if cache is not None and cache.size(0):
            if (
                history_out is not None
                and history_out.ndim == 4
                and history_out.stride(3) == 1
                and history_out.device == new_kv.device
                and history_out.dtype == new_kv.dtype
                and tuple(history_out.shape) == (batch, self.h, int(cache.shape[2]) + width, 2 * self.d_k)
                and history_out.untyped_storage().data_ptr() != cache.untyped_storage().data_ptr()
            ):
                torch.cat((cache, new_kv), dim=2, out=history_out)
                history = history_out
            else:
                history = torch.cat((cache, new_kv), dim=2)
        else:
            history = new_kv
        keys, values = history.chunk(2, dim=-1)
        nk = int(keys.shape[2])
        inv_sqrt_d = 1.0 / math.sqrt(self.d_k)
        rel_kernel = _get_flow_rel_shift_kernel()
        mask_ok = (
            mask is None
            or not mask.size(2)
            or (
                mask.is_cuda
                and mask.device == query.device
                and mask.ndim == 3
                and int(mask.shape[0]) in (1, batch)
                and int(mask.shape[1]) in (1, width)
                and int(mask.shape[2]) >= nk
            )
        )
        pos_len_used = nk + width - 1
        fast_rel = (
            rel_kernel is not None
            and mask_ok
            and int(pos_emb.shape[0]) == 1
            and int(pos_emb.shape[1]) == 2 * nk - 1
            and 0 < width <= nk <= 2048
        )
        if fast_rel:
            # rel_shift only indexes [k + width - 1 - q] in [0, nk + width - 2].
            # Slice pos_emb before pointwise linear_pos to cut pos projection FLOPs ~44%,
            # and run zero-broadcast head-batched NN bmm without copying a (B, H, W, P) buffer.
            if type(self.linear_pos) is nn.Linear and not _has_hooks_or_parametrizations(self.linear_pos):
                pos_slice = pos_emb[:, :pos_len_used, :]
                pos_proj = _linear_nn_fp32(
                    pos_slice.reshape(pos_len_used, int(pos_slice.shape[2])), self.linear_pos, self.linear_pos.bias
                ).view(pos_len_used, self.h, self.d_k)
            else:
                pos_proj = self.linear_pos(pos_emb).view(1, -1, self.h, self.d_k)[0, :pos_len_used]
            pos_t = pos_proj.permute(1, 2, 0).contiguous()  # (H, D, P) contiguous NN
            qv_h = (q + self.pos_bias_v).permute(2, 0, 1, 3).reshape(self.h, batch * width, self.d_k)
            # Strided (B, H, W, P) view has stride(-1) == 1; kernel reads arbitrary (sp_b, sp_h, sp_q).
            positional = torch.bmm(qv_h, pos_t).view(self.h, batch, width, pos_len_used).transpose(0, 1)
            additive = torch.empty((batch, self.h, width, nk), device=query.device, dtype=query.dtype)
            has_mask = mask is not None and bool(mask.size(2))
            sm_b = (int(mask.stride(0)) if int(mask.shape[0]) > 1 else 0) if has_mask else 0
            sm_q = (int(mask.stride(1)) if int(mask.shape[1]) > 1 else 0) if has_mask else 0
            sm_k = int(mask.stride(2)) if has_mask else 0
            block_k = 1 << (nk - 1).bit_length()
            if block_k < 16:
                block_k = 16
            with torch.accelerator.device_index(query.device.index):
                rel_kernel[(batch * self.h, width)](
                    positional,
                    mask if has_mask else positional,
                    additive,
                    self.h,
                    width,
                    nk,
                    int(positional.stride(0)),
                    int(positional.stride(1)),
                    int(positional.stride(2)),
                    sm_b,
                    sm_q,
                    sm_k,
                    int(additive.stride(0)),
                    int(additive.stride(1)),
                    int(additive.stride(2)),
                    inv_sqrt_d,
                    has_mask=has_mask,
                    block_k=block_k,
                    num_warps=4,
                )
        else:
            positions = self.linear_pos(pos_emb).view(pos_emb.shape[0], -1, self.h, self.d_k).transpose(1, 2)
            qv = (q + self.pos_bias_v).transpose(1, 2)
            positional = torch.matmul(qv, positions.transpose(-1, -2))
            if positional.shape[-1] != nk:
                positional = self.rel_shift(positional)
            additive = positional * inv_sqrt_d
            if mask is not None and mask.size(2):
                additive = additive.masked_fill(mask[:, None, :, :nk] == 0, float("-inf"))
        result = F.scaled_dot_product_attention((q + self.pos_bias_u).transpose(1, 2), keys, values, attn_mask=additive)
        out_2d = result.transpose(1, 2).reshape(batch * width, channels)
        if type(self.linear_out) is nn.Linear and not _has_hooks_or_parametrizations(self.linear_out):
            out = _linear_nn_fp32(out_2d, self.linear_out, self.linear_out.bias).view(batch, width, channels)
        else:
            out = self.linear_out(out_2d.view(batch, width, channels))
        return out, history

    def forward(self, query, key, value, mask=None, pos_emb=None, cache=None):
        qkv = (self.linear_q, self.linear_k, self.linear_v)
        weights = tuple(layer.weight for layer in qkv)
        biases = tuple(layer.bias for layer in qkv)
        is_fp16_path = query.dtype == torch.float16 or (
            query.dtype == torch.float32
            and torch.is_autocast_enabled("cuda")
            and torch.get_autocast_dtype("cuda") == torch.float16
        )
        is_fp32_batched = (
            query.dtype == torch.float32
            and query.ndim == 3
            and int(query.shape[0]) >= 2
            and not torch.is_autocast_enabled("cuda")
            and not torch.backends.cuda.matmul.allow_tf32
            and torch.version.hip is None
            and pos_emb is not None
            and pos_emb.is_cuda
            and pos_emb.device == query.device
            and pos_emb.dtype == torch.float32
            and self.pos_bias_u.is_cuda
            and self.pos_bias_u.device == query.device
            and self.pos_bias_u.dtype == torch.float32
            and self.pos_bias_v.is_cuda
            and self.pos_bias_v.device == query.device
            and self.pos_bias_v.dtype == torch.float32
            and (
                cache is None
                or not cache.size(0)
                or (cache.is_cuda and cache.device == query.device and cache.dtype == torch.float32)
            )
            and all(w.is_cuda and w.device == query.device and w.dtype == torch.float32 for w in weights)
            and all(
                b is not None and b.is_cuda and b.device == query.device and b.dtype == torch.float32 for b in biases
            )
            and not any(_has_hooks_or_parametrizations(layer) for layer in qkv)
        )
        if (
            self.training
            or torch.is_grad_enabled()
            or not query.is_cuda
            or not (is_fp16_path or is_fp32_batched)
            or query is not key
            or query is not value
            or pos_emb is None
            or pos_emb.ndim != 3
            or any(b is None for b in biases)
            or any(t.is_inference() for t in (*weights, *biases))
        ):
            kwargs = {k: v for k, v in (("mask", mask), ("pos_emb", pos_emb), ("cache", cache)) if v is not None}
            return super().forward(query, key, value, **kwargs)

        if is_fp32_batched:
            return self._forward_fp32_batched(query, mask, pos_emb, cache, weights, biases)

        weight, bias = _cached(
            self, "_packed_flow_qkv", (*weights, *biases), lambda: (torch.cat(weights).half(), torch.cat(biases).half())
        )
        batch, width, channels = query.shape
        q, k, v = F.linear(query, weight, bias).view(batch, width, 3, self.h, self.d_k).unbind(2)
        history = torch.cat((k, v), dim=-1).transpose(1, 2)
        if cache is not None and cache.size(0):
            history = torch.cat((cache, history), dim=2)
        keys, values = history.chunk(2, dim=-1)
        positions = self.linear_pos(pos_emb).view(pos_emb.shape[0], -1, self.h, self.d_k).transpose(1, 2)
        positional = torch.matmul((q + self.pos_bias_v).transpose(1, 2), positions.transpose(-1, -2))
        if positional.shape[-1] != keys.shape[2]:
            positional = self.rel_shift(positional)
        additive = positional / math.sqrt(self.d_k)
        if mask is not None and mask.size(2):
            additive = additive.masked_fill(mask[:, None, :, : keys.shape[2]] == 0, float("-inf"))
        result = F.scaled_dot_product_attention((q + self.pos_bias_u).transpose(1, 2), keys, values, attn_mask=additive)
        return self.linear_out(result.transpose(1, 2).reshape(batch, width, channels)), history


class FlowFFNLinear(nn.Linear):
    """Strict-IEEE FP32 NN linear for batched (B >= 2) FlowEncoder FFN layers; B=1 stays 0-ULP TN."""

    def __init__(self, source: nn.Linear):
        super().__init__(source.in_features, source.out_features, bias=source.bias is not None, device="meta")
        self.weight = source.weight
        self.bias = source.bias
        self.train(source.training)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if (
            not self.training
            and not torch.is_grad_enabled()
            and x.is_cuda
            and torch.version.hip is None
            and x.dtype == torch.float32
            and x.ndim == 3
            and int(x.shape[0]) >= 2
            and not torch.is_autocast_enabled("cuda")
            and not torch.backends.cuda.matmul.allow_tf32
            and not _has_hooks_or_parametrizations(self)
        ):
            return _linear_nn_fp32(x.reshape(-1, x.shape[-1]), self, self.bias).view(*x.shape[:-1], -1)
        return F.linear(x, self.weight, self.bias)


def prepare_flow_attention(encoder):
    for layers in (getattr(encoder, "encoders", ()), getattr(encoder, "up_encoders", ())):
        for layer in layers:
            if type(getattr(layer, "self_attn", None)) is RelPositionMultiHeadedAttention:
                layer.self_attn = CudaFlowSelfAttention(layer.self_attn)
            ff = getattr(layer, "feed_forward", None)
            if ff is not None and not _has_hooks_or_parametrizations(ff):
                for attr in ("w_1", "w_2"):
                    lin = getattr(ff, attr, None)
                    if type(lin) is nn.Linear and not _has_hooks_or_parametrizations(lin):
                        setattr(ff, attr, FlowFFNLinear(lin))
