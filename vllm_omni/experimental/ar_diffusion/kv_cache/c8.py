# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Persistent MXFP8 pages for eager, non-causal Ascend self-attention."""

from __future__ import annotations

import torch

PAGE_SIZE = 64
HEAD_DIM = 128
GROUP_SIZE = 32
Tail = tuple[torch.Tensor, torch.Tensor]


def page_bytes(num_heads: int) -> int:
    """Bytes for one physical page of one layer, including E8M0 scales."""
    values = 2 * num_heads * PAGE_SIZE * HEAD_DIM
    return values + values // GROUP_SIZE


def _quantize(x: torch.Tensor, axis: int) -> tuple[torch.Tensor, torch.Tensor]:
    import torch_npu

    return torch_npu.npu_dynamic_mx_quant(x, axis=axis, dst_type=torch.float8_e4m3fn)


def _pack(x: torch.Tensor) -> torch.Tensor:
    """Pad only the last page. Actual lengths exclude padding from attention."""
    padding = -len(x) % PAGE_SIZE
    if padding:
        x = torch.nn.functional.pad(x, (0, 0, 0, 0, 0, padding))
    return x.reshape(-1, PAGE_SIZE, x.size(1), HEAD_DIM).transpose(1, 2).contiguous()


class C8Pages:
    """One layer's pool. The single in-flight forward also owns one scratch page."""

    def __init__(self, num_pages: int, heads: int, device: torch.device):
        self.private = num_pages
        self.heads = heads
        self.buffers = [
            torch.empty((num_pages + 1, heads, *shape), device=device, dtype=torch.uint8)
            for shape in ((PAGE_SIZE, HEAD_DIM), (PAGE_SIZE, HEAD_DIM), (PAGE_SIZE, 2, 2), (1, HEAD_DIM, 2))
        ]

    def run(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        table: torch.Tensor,
        length: int,
        scale: float,
        commit: bool,
        tails: dict[int, Tail],
        layer: int,
    ) -> torch.Tensor:
        """Refresh current pages and publish the BF16 tail only on commit."""
        if q.ndim != 3 or q.shape[1:] != (self.heads, HEAD_DIM) or not len(q):
            raise ValueError("C8 expects nonempty [tokens, local_heads, 128] queries")
        if any(
            x.shape != q.shape or x.dtype != torch.bfloat16 or x.device != self.buffers[0].device for x in (q, k, v)
        ):
            raise ValueError("C8 requires matching BF16 Q/K/V on the page device")
        end = (length + PAGE_SIZE - 1) // PAGE_SIZE
        if length < len(k) or table.ndim != 2 or table.size(0) != 1 or table.size(1) < end:
            raise ValueError("C8 requires one block table row covering the visible sequence")
        if table.dtype != torch.int32 or table.device != q.device:
            raise ValueError("C8 requires an int32 block table on the page device")

        first, offset = divmod(length - len(k), PAGE_SIZE)
        if offset:
            old = tails.get(layer)
            if old is None or any(len(x) != offset for x in old):
                raise RuntimeError("C8 history tail mismatch")
            k = torch.cat((old[0], k))
            v = torch.cat((old[1], v))
            original = table
            table = table.clone()
            table[:, first] = self.private

        keys, key_scales = _quantize(_pack(k), -1)
        values, value_scales = _quantize(_pack(v), -2)
        ids = table[0, first:end].long()
        data = (keys, values, key_scales, value_scales)
        for buf, src in zip(self.buffers, data, strict=True):
            buf.index_copy_(0, ids, src.view(torch.uint8))
        out = self._attend(q.contiguous(), table, length, scale, keys.dtype, key_scales.dtype)
        if commit:
            if offset:
                dest = original[0, first : first + 1].long()
                for buf, src in zip(self.buffers, data, strict=True):
                    buf.index_copy_(0, dest, src[:1].view(torch.uint8))
            rem = length % PAGE_SIZE
            if rem:
                tails[layer] = (k[-rem:].clone(), v[-rem:].clone())
            else:
                tails.pop(layer, None)
        return out

    def _attend(
        self,
        query: torch.Tensor,
        table: torch.Tensor,
        length: int,
        scale: float,
        dtype: torch.dtype,
        scale_dtype: torch.dtype,
    ) -> torch.Tensor:
        import torch_npu

        q, qs = _quantize(query, -1)
        k, v, ks, vs = self.buffers
        e8m0 = torch_npu.float8_e8m0fnu
        return torch_npu.npu_fused_infer_attention_score_v2(
            q,
            k.view(dtype),
            v.view(dtype),
            input_layout="TND",
            actual_seq_qlen=[len(q)],
            actual_seq_kvlen=[length],
            num_query_heads=self.heads,
            num_key_value_heads=self.heads,
            softmax_scale=scale,
            block_size=PAGE_SIZE,
            block_table=table,
            query_quant_mode=6,
            key_quant_mode=6,
            value_quant_mode=8,
            dequant_scale_query=qs,
            dequant_scale_key=ks.view(scale_dtype),
            dequant_scale_value=vs.view(scale_dtype),
            query_dtype=torch.float8_e4m3fn,
            key_dtype=dtype,
            value_dtype=dtype,
            dequant_scale_query_dtype=e8m0,
            dequant_scale_key_dtype=e8m0,
            dequant_scale_value_dtype=e8m0,
            out_dtype=query.dtype,
        )[0]
