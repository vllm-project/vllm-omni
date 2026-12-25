# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""NPU FA over a prepacked Ulysses send buffer with replicated prefix KV."""

import torch
import torch.distributed as dist


class UlyssesExchange:
    """Exchange prepacked head shards, overlapping separate chunks when requested."""

    def __init__(self, qkv, peers, chunks, group):
        if (
            qkv.ndim != 5
            or qkv.shape[:2] != (3, 1)
            or not qkv.numel()
            or not qkv.is_contiguous()
            or qkv.dtype != torch.bfloat16
            or qkv.device.type != "npu"
        ):
            raise ValueError("expected a dense BF16 [3,1,M,heads,D] send buffer")
        self.total_heads, self.dim = qkv.shape[-2:]
        if peers < 2 or chunks <= 0 or self.total_heads % (peers * chunks) or dist.get_world_size(group) != peers:
            raise ValueError("expected evenly divisible heads and a pure Ulysses group")
        self.group = group
        self.heads = self.total_heads // (peers * chunks)
        self.start = dist.get_rank(self.group) * (self.total_heads // peers)
        self.send = qkv.view(chunks, peers, 3, -1, self.heads, self.dim)
        self.recv = torch.empty_like(self.send)
        self.out = torch.empty(qkv.shape[1:], dtype=qkv.dtype, device=qkv.device).view_as(self.send[:, :, 0])

    def _exchange(self, dst, src):
        return dist.all_to_all_single(dst, src, group=self.group, async_op=True)

    def __call__(self, key, value):
        import torch_npu

        if (
            key.ndim != 4
            or key.shape[0] != 1
            or key.shape[-2:] != (self.total_heads, self.dim)
            or value.shape != key.shape
            or any(t.device != self.send.device or t.dtype != self.send.dtype for t in (key, value))
        ):
            raise ValueError("expected matching BF16 prefix KV [1,P,heads,D] on the send device")

        # Enqueue the next independent head group before consuming the first.
        # Work.wait inserts a stream dependency at the first actual reader.
        incoming = [self._exchange(dst, src) for dst, src in zip(self.recv, self.send, strict=True)]
        outgoing = []
        for i, work in enumerate(incoming):
            work.wait()
            q, k, v = self.recv[i].unbind(1)
            q = q.reshape(1, -1, self.heads, self.dim)
            first = self.start + i * self.heads
            last = first + self.heads
            # Concatenate the per-source views directly with the prefix.
            # Reshaping the strided K/V slices first would copy both tensors.
            k = torch.cat((key[0, :, first:last], *k.unbind(0)), dim=0).unsqueeze(0)
            v = torch.cat((value[0, :, first:last], *v.unbind(0)), dim=0).unsqueeze(0)
            result = torch_npu.npu_fusion_attention(
                q, k, v, head_num=self.heads, input_layout="BSND", scale=self.dim**-0.5, keep_prob=1.0, inner_precise=0
            )[0]
            outgoing.append(self._exchange(self.out[i], result.view_as(self.out[i])))
        for work in outgoing:
            work.wait()
        return self.out.permute(2, 1, 0, 3, 4).reshape(1, -1, self.total_heads, self.dim)
