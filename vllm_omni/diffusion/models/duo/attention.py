# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exact single-pass paged frame-v5 attention with direct FP32 normalization."""

from __future__ import annotations

import math

import torch
from vllm.triton_utils import tl, triton

from .contracts import visible

_LOG2_E = math.log2(math.e)
_PAGED_KV_STAGE3_SHARED_BYTES = 65536
_PAGED_KV_LARGE_TILE_SHARED_BYTES = 98304


@triton.jit(do_not_specialize=["start", "end", "group"])
def paged_kv_attention(
    q,
    k,
    v,
    pk,
    pv,
    slots,
    lengths,
    output_ptr,
    qs0: tl.constexpr,
    qs1: tl.constexpr,
    ks0: tl.constexpr,
    ks1: tl.constexpr,
    vs0: tl.constexpr,
    vs1: tl.constexpr,
    h: tl.constexpr,
    kh: tl.constexpr,
    d: tl.constexpr,
    start,
    end,
    group,
    cap: tl.constexpr,
    scale_log2: tl.constexpr,
    bq: tl.constexpr,
    bk: tl.constexpr,
    bd: tl.constexpr,
):
    row = start + tl.program_id(0) * bq + tl.arange(0, bq)
    head = tl.program_id(1)
    kv_head = head // (h // kh)
    dim = tl.arange(0, bd)
    q_mask = (row[:, None] < end) & (dim[None, :] < d)
    q_val = tl.load(q + row[:, None] * qs0 + head * qs1 + dim[None, :], q_mask, 0)
    maximum = tl.full((bq,), -float("inf"), tl.float32)
    denominator = tl.zeros((bq,), tl.float32)
    accumulator = tl.zeros((bq, bd), tl.float32)
    length = tl.load(lengths + group)
    for base in range(0, tl.cdiv(length, bk)):
        col = base * bk + tl.arange(0, bk)
        slot = tl.load(slots + group * cap + col, col < length, 0)
        past = slot >= 0
        current = -slot - 1
        k_mask = (col[:, None] < length) & (dim[None, :] < d)
        past_off = slot[:, None] * kh * d + kv_head * d + dim[None, :]
        k_ptr = tl.where(past[:, None], pk + past_off, k + current[:, None] * ks0 + kv_head * ks1 + dim[None, :])
        v_ptr = tl.where(past[:, None], pv + past_off, v + current[:, None] * vs0 + kv_head * vs1 + dim[None, :])
        key = tl.load(k_ptr, k_mask, 0)
        value = tl.load(v_ptr, k_mask, 0)
        score = tl.dot(q_val, tl.trans(key)).to(tl.float32) * scale_log2
        score = tl.where(col[None, :] < length, score, -float("inf"))
        new_max = tl.maximum(maximum, tl.max(score, 1))
        weight = tl.math.exp2(score - new_max[:, None])
        correction = tl.math.exp2(maximum - new_max)
        accumulator = accumulator * correction[:, None] + tl.dot(weight.to(value.dtype), value)
        denominator = denominator * correction + tl.sum(weight, 1)
        maximum = new_max
    tl.store(output_ptr + (row[:, None] * h + head) * d + dim[None, :], accumulator / denominator[:, None], q_mask)


def _paged_kv_smem_limit(device: torch.device) -> int:
    try:
        props = torch.cuda.get_device_properties(device)
        limit = getattr(props, "shared_memory_per_block_optin", None) or getattr(props, "shared_memory_per_block", None)
        return int(limit) if limit is not None else 0
    except Exception:  # noqa: BLE001
        return 0


class RealizationPagedAttentionPlan:
    """Persistent metadata addresses compiling exact visible KV slots per domain."""

    DEFAULT_QUERY_TILE = 32

    @staticmethod
    def _launches(groups) -> tuple[tuple[int, int, int], ...]:
        launches: list[tuple[int, int, int]] = []
        previous = None
        for i, g in enumerate(groups):
            identity = (g.sample, g.block, g.kind)
            if previous == identity and launches[-1][2] == g.start:
                launches[-1] = (launches[-1][0], launches[-1][1], g.end)
            else:
                launches.append((i, g.start, g.end))
            previous = identity
        return tuple(launches)

    def __init__(
        self,
        groups,
        cache=None,
        pool=None,
        *,
        capacity: int,
        device: torch.device | str,
        clean_history_chunks: int | None = None,
        text_valid_rows: torch.Tensor | None = None,
    ) -> None:
        if type(capacity) is not int or capacity < 1:
            raise ValueError("Positive integer KV capacity required")
        if clean_history_chunks is not None and (type(clean_history_chunks) is not int or clean_history_chunks < 0):
            raise ValueError("clean_history_chunks must be a nonnegative integer")
        if (cache is None) != (pool is None):
            raise ValueError("Provide both cache and pool or neither when constructing attention plan")
        self.query_tile, self.ranges, self.launches = (
            self.DEFAULT_QUERY_TILE,
            tuple((g.start, g.end) for g in groups),
            self._launches(groups),
        )
        self.capacity, self.clean_history_chunks, self.device = capacity, clean_history_chunks, torch.device(device)
        self.slots = torch.zeros((len(groups), capacity), device=self.device, dtype=torch.long)
        self.lengths = torch.zeros(len(groups), device=self.device, dtype=torch.int32)
        self._ready = False
        self._metadata_key: tuple[object, ...] | None = None
        self._bound_pool_id: int | None = None
        self.metadata_updates = 0
        smem = _paged_kv_smem_limit(self.device) if self.device.type == "cuda" else 0
        self._num_stages = 3 if smem >= _PAGED_KV_STAGE3_SHARED_BYTES else 1
        self._large_q_tile = smem >= _PAGED_KV_LARGE_TILE_SHARED_BYTES
        if cache is not None and pool is not None:
            self.update(groups, cache, pool, text_valid_rows=text_valid_rows)

    def sees_past(self, query, key) -> bool:
        if (
            self.clean_history_chunks is not None
            and key.kind == "clean"
            and key.block < query.block - self.clean_history_chunks
        ):
            return False
        return visible(query, key)

    def update(self, groups, cache, pool, *, text_valid_rows: torch.Tensor | None = None) -> None:
        """Compile visible physical/scratch KV slots, omitting dummy text [t, T)."""
        pool.validate(cache)
        groups = tuple(groups)
        if tuple((g.start, g.end) for g in groups) != self.ranges or self._launches(groups) != self.launches:
            raise ValueError("Realization query geometry or domain coalescing differs from captured plan")
        valid_t: int | None = None
        if text_valid_rows is not None:
            if (
                not isinstance(text_valid_rows, torch.Tensor)
                or text_valid_rows.shape != (1,)
                or text_valid_rows.dtype != torch.int32
            ):
                raise ValueError("Realization text_valid_rows must be an int32 scalar buffer")
            if (valid_t := int(text_valid_rows.item())) < 1:
                raise ValueError(f"Realization text_valid_rows must be positive, got {valid_t}")

        key = (id(pool), cache.lease, cache.epoch, groups, valid_t)
        if self._ready and self._metadata_key == key:
            return

        maps = []
        for q in groups:
            row: list[int] = []
            for span in cache.spans:
                if self.sees_past(q, span.group):
                    row.extend(
                        span.block_ids[i // pool.page_size] * pool.page_size + i % pool.page_size
                        for i in range(span.group.end - span.group.start)
                    )
            for k in groups:
                if visible(q, k):
                    end = k.start + valid_t if k.kind == "text" and valid_t is not None else k.end
                    if end > k.end:
                        raise ValueError(
                            f"Realization text_valid_rows={valid_t} exceeds text capacity {k.end - k.start}"
                        )
                    row.extend(-(i + 1) for i in range(k.start, end))
            if not row or len(row) > self.capacity:
                raise ValueError("All-masked Realization query or KV capacity exceeded")
            maps.append(row)

        slots = torch.zeros(self.slots.shape, dtype=torch.long, device="cpu")
        for i, row in enumerate(maps):
            slots[i, : len(row)] = torch.tensor(row, dtype=torch.long, device="cpu")
        self.slots.copy_(slots)
        self.lengths.copy_(torch.tensor([len(r) for r in maps], dtype=torch.int32, device="cpu"))
        self._ready, self._metadata_key, self._bound_pool_id = True, key, id(pool)
        self.metadata_updates += 1

    def _forward_eager(self, q, k, v, pool, layer: int, scale: float) -> torch.Tensor:
        """Exact slot-indexed joint softmax reference reading only compiled slots."""
        past_k, past_v = pool.storage[layer, 0].flatten(0, 1), pool.storage[layer, 1].flatten(0, 1)
        output, repeat = torch.empty(q.shape, device=q.device, dtype=q.dtype), q.shape[1] // k.shape[1]
        for group, start, end in self.launches:
            length = int(self.lengths[group].item())
            slot_ids = self.slots[group, :length]
            is_past = slot_ids >= 0
            k_g = torch.empty((length, k.shape[1], k.shape[2]), device=q.device, dtype=torch.float32)
            v_g = torch.empty_like(k_g)
            if bool(is_past.any()):
                k_g[is_past], v_g[is_past] = (
                    past_k.index_select(0, slot_ids[is_past]).float(),
                    past_v.index_select(0, slot_ids[is_past]).float(),
                )
            if bool((is_cur := ~is_past).any()):
                cs = -slot_ids[is_cur] - 1
                k_g[is_cur], v_g[is_cur] = k.index_select(0, cs).float(), v.index_select(0, cs).float()
            if repeat > 1:
                k_g, v_g = k_g.repeat_interleave(repeat, dim=1), v_g.repeat_interleave(repeat, dim=1)
            scores = torch.matmul(q[start:end].float().transpose(0, 1), k_g.transpose(0, 1).transpose(-2, -1)) * scale
            output[start:end] = (
                torch.matmul(torch.softmax(scores, dim=-1), v_g.transpose(0, 1)).transpose(0, 1).to(q.dtype)
            )
        return output

    def forward(self, q, k, v, pool, layer: int, scale: float) -> torch.Tensor:
        if not self._ready or self._bound_pool_id != id(pool):
            raise ValueError("RealizationPagedAttentionPlan must be updated against this pool before forward")
        expected_rows = self.ranges[-1][1] if self.ranges else 0
        if (
            any(t.ndim != 3 for t in (q, k, v))
            or q.shape[0] != expected_rows
            or k.shape[0] != expected_rows
            or q.shape[2] != k.shape[2]
            or k.shape != v.shape
            or q.shape[1] % k.shape[1]
            or not (0 <= layer < pool.storage.shape[0])
            or tuple(k.shape[1:]) != tuple(pool.storage.shape[4:])
        ):
            raise ValueError("Invalid Realization q/k/v or pool geometry")
        if not (q.dtype == k.dtype == v.dtype == pool.storage.dtype):
            raise TypeError(
                f"Realization attention/KV dtype mismatch: "
                f"q={q.dtype}, k={k.dtype}, v={v.dtype}, pool={pool.storage.dtype}"
            )
        if not (q.device == k.device == v.device == pool.device == self.device):
            raise ValueError("Realization attention/KV tensors and pool must reside on plan device")
        if (
            q.device.type != "cuda"
            or q.dtype not in (torch.bfloat16, torch.float16)
            or not pool.storage.is_contiguous()
        ):
            return self._forward_eager(q, k, v, pool, layer, scale)
        q, k, v = (t if t.stride(2) == 1 else t.contiguous() for t in (q, k, v))
        output = torch.empty(q.shape, device=q.device, dtype=q.dtype)
        bd, pk, pv, scale_log2 = (
            max(16, triton.next_power_of_2(q.shape[2])),
            pool.storage[layer, 0],
            pool.storage[layer, 1],
            scale * _LOG2_E,
        )
        for group, start, end in self.launches:
            n_q = end - start
            if n_q > 64 and self._large_q_tile and self.query_tile == self.DEFAULT_QUERY_TILE:
                query_tile, num_warps, num_stages = 128, 8, 2
            else:
                query_tile, num_warps, num_stages = (16 if n_q <= 16 else self.query_tile), 4, self._num_stages
            paged_kv_attention[(triton.cdiv(n_q, query_tile), q.shape[1])](
                q,
                k,
                v,
                pk,
                pv,
                self.slots,
                self.lengths,
                output,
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
                scale_log2,
                query_tile,
                64,
                bd,
                num_warps=num_warps,
                num_stages=num_stages,
            )
        return output
