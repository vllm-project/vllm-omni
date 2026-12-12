# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exact paged frame-v5 attention, one joint online softmax per query domain.

Only page/slot metadata is compiled on the host. The GPU reads physical pages
in place; current k/v stay in scratch. No historical tensor gather, dense mask,
or independent-softmax addition. Partial pages are represented by exact slots.
"""

from __future__ import annotations

import torch
from vllm.triton_utils import triton

from .attention_normalize import merge_kv_partial, split_kv_partial
from .contracts import visible


class RealizationPagedAttentionPlan:
    """Build one forward's page and scratch slot tables for all layers."""

    @staticmethod
    def _launches(groups):
        launches, previous = [], None
        for i, g in enumerate(groups):
            identity = (g.sample, g.block, g.kind)
            if previous == identity and launches[-1][2] == g.start:
                launches[-1] = (launches[-1][0], launches[-1][1], g.end)
            else:
                launches.append((i, g.start, g.end))
            previous = identity
        return tuple(launches)

    def __init__(self, groups, cache, pool, *, capacity, device):
        if capacity < 1:
            raise ValueError("Positive KV capacity required")
        pool.validate(cache)
        self.launches = self._launches(groups)
        self.capacity = capacity
        self._normalize_scratch = {}
        maps = []
        for q in groups:
            row = []
            for span in cache.spans:
                if visible(q, span.group):
                    n = span.group.end - span.group.start
                    row.extend(
                        span.block_ids[i // pool.page_size] * pool.page_size + i % pool.page_size for i in range(n)
                    )
            for k in groups:
                if visible(q, k):
                    row.extend(-(i + 1) for i in range(k.start, k.end))
            if not row or len(row) > self.capacity:
                raise ValueError("All-masked Realization query or KV capacity exceeded")
            maps.append(row)
        # Build on CPU then one bounded metadata copy. No per-layer history copy.
        slots = torch.zeros((len(groups), capacity), dtype=torch.long, device="cpu")
        for i, row in enumerate(maps):
            slots[i, : len(row)] = torch.tensor(row, device="cpu")
        self.slots = slots.to(device)
        self.lengths = torch.tensor([len(row) for row in maps], dtype=torch.int32).to(device)

    def forward(self, q, k, v, pool, layer, scale):
        if q.device.type != "cuda" or q.dtype not in (torch.bfloat16, torch.float16):
            raise ValueError("Paged Realization kernel requires prepared CUDA BF16/FP16 input")
        if q.shape[2] != k.shape[2] or k.shape != v.shape or q.shape[1] % k.shape[1]:
            raise ValueError("Invalid Realization q/k/v head geometry")
        output = torch.empty_like(q)
        # Keep one partition: the original online-softmax reduction order is
        # unchanged. All layers reuse this scratch in stream order.
        scratch_key = (tuple(q.shape), q.device)
        if scratch_key not in self._normalize_scratch:
            partial = torch.empty((1, *q.shape), device=q.device, dtype=torch.float32)
            maximum = torch.empty((1, q.shape[0], q.shape[1]), device=q.device, dtype=torch.float32)
            self._normalize_scratch[scratch_key] = (partial, maximum, torch.empty_like(maximum))
        partial, maximum, denominator = self._normalize_scratch[scratch_key]
        # Equal (sample, block, kind) domains have identical visible key slots.
        # Their adjacent rows may share a launch without changing softmax.
        for group, start, end in self.launches:
            # Tiny query domains otherwise spend tensor-core work on masked rows.
            # Keep the wider tile for the video/audio domain.
            query_tile = 16 if end - start <= 16 else 32
            split_kv_partial[(triton.cdiv(end - start, query_tile), q.shape[1], 1)](
                q,
                k,
                v,
                pool.storage[layer, 0],
                pool.storage[layer, 1],
                self.slots,
                self.lengths,
                partial,
                q.stride(0),
                q.stride(1),
                k.stride(0),
                k.stride(1),
                v.stride(0),
                v.stride(1),
                q.shape[1],
                k.shape[1],
                q.shape[2],
                start,
                end,
                group,
                self.capacity,
                scale,
                query_tile,
                64,
                triton.next_power_of_2(q.shape[2]),
                maximum,
                denominator,
                1,
                q.shape[0],
                num_warps=4,
            )
            merge_kv_partial[(end - start, q.shape[1])](
                partial,
                maximum,
                denominator,
                output,
                q.shape[0],
                q.shape[1],
                q.shape[2],
                start,
                end,
                1,
                1,
                triton.next_power_of_2(q.shape[2]),
                num_warps=4,
            )
        return output
