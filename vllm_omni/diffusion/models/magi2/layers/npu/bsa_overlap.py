# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Head-chunked BSA for MAGI-2's uneven packed Ulysses shards."""

from __future__ import annotations

from itertools import accumulate
from typing import TYPE_CHECKING, NamedTuple

import torch
import torch.distributed as dist
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

from .bsa import full_block_attention

if TYPE_CHECKING:
    from vllm_omni.diffusion.data import OmniDiffusionConfig

    from ...attention import VarlenHandler
    from ...parallel import Magi2ParallelGroup

logger = init_logger(__name__)


def configure_bsa_overlap(model: torch.nn.Module, config: OmniDiffusionConfig) -> None:
    """Share one staging workspace across the model's packed attention layers."""
    from vllm_omni.diffusion.attention.parallel.factory import _npu_chunk_sizes

    from ...attention import Magi2PackedAttentionKernel

    p = config.parallel_config
    chunks = p.ulysses_overlap_chunks
    sizes = (config.additional_config or {}).get("ulysses_overlap_chunk_sizes")
    widths = _npu_chunk_sizes(sizes, chunks, p.ulysses_degree)
    if (
        chunks < 2
        or p.ulysses_degree != 4
        or p.tensor_parallel_size != 1
        or p.ulysses_a2a_backend == "copy_engine"
        or p.use_hsdp
    ):
        return
    if widths is None:
        if 6 % chunks:
            return
        widths = (6 // chunks,) * chunks
    if sum(widths) != 6:
        logger.warning_once("MAGI-2 USP4 expects six heads per rank, skipping overlap for %s", widths)
        return
    runner = BSAOverlap(widths, explicit=sizes is not None)
    for module in model.modules():
        if isinstance(module, Magi2PackedAttentionKernel):
            module.overlap = runner


@triton.jit
def _stripe_kernel(
    x,
    wire,
    tokens,
    start,
    stride: tl.constexpr,
    width: tl.constexpr,
    rows: tl.constexpr,
    cols: tl.constexpr,
    reverse: tl.constexpr,
):
    tiles = tl.cdiv(tokens, rows)
    for job in range(tl.program_id(0), 4 * tiles, tl.num_programs(0)):
        peer = job // tiles
        row = (job - peer * tiles) * rows + tl.arange(0, rows)
        col = tl.arange(0, cols)
        src = row[:, None] * stride + (peer * 6 + start) * 128 + col[None, :]
        dst = (peer * tokens + row[:, None]) * (128 * width) + col[None, :]
        valid = row[:, None] < tokens
        if cols != 128 * width:
            valid = valid & (col[None, :] < 128 * width)
        if reverse:
            tl.store(x + src, tl.load(wire + dst, mask=valid, other=0.0), mask=valid)
        else:
            tl.store(wire + dst, tl.load(x + src, mask=valid, other=0.0), mask=valid)


def _stripe(x: torch.Tensor, wire: torch.Tensor, start: int, width: int, reverse: bool = False) -> None:
    """Copy a head slice per peer between [S,24,128] and contiguous [4*S,width,128]."""
    cols = triton.next_power_of_2(width * 128)
    _stripe_kernel[(56,)](x, wire, x.size(0), start, x.stride(0), width, 8192 // cols, cols, reverse)


class _Chunk(NamedTuple):
    start: int
    width: int
    send: torch.Tensor
    recv: torch.Tensor
    post: torch.Tensor


class BSAOverlap:
    """One eager worker issues all layers in order on the same compute stream."""

    def __init__(self, widths: tuple[int, ...], *, explicit: bool = True) -> None:
        if sum(widths) != 6 or any(type(w) is not int or w <= 0 for w in widths):
            raise ValueError("MAGI-2 USP4 chunks must partition six heads")
        self.widths = widths
        self.explicit = explicit
        self.layout: tuple | None = None
        self.parts: list[_Chunk] = []
        self.exact: bool | None = None
        self._stream = None

    def try_run(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        varlen: VarlenHandler,
        sizes: list[int],
        sink: torch.Tensor,
        group: Magi2ParallelGroup,
    ) -> torch.Tensor | None:
        from vllm_omni.diffusion.attention.layer import _NPU_OVERLAP_MIN_CHUNK_BYTES, _stream_capture_active

        if (
            group.world_size != 4
            or len(sizes) != 4
            or min(sizes) <= 0
            or q.device.type != "npu"
            or sink.ndim != 2
            or sink.shape[1] != 24
            or not sink.numel()
            or sum(sizes) * 6 * 128 >= 2**31
            or _stream_capture_active("npu")
        ):
            return None
        smallest_peer_bytes = min(sizes) * self.widths[0] * 128 * q.element_size()
        if not self.explicit and smallest_peer_bytes < _NPU_OVERLAP_MIN_CHUNK_BYTES:
            return None
        local = sizes[group.rank]
        if any(
            x.shape != (local, 24, 128)
            or x.device != q.device
            or x.dtype != torch.bfloat16
            or x.stride()[1:] != (128, 1)
            or max(sizes) * max(x.stride(0), 24 * 128) >= 2**31
            for x in (q, k, v)
        ):
            return None

        stream = torch.npu.current_stream(q.device)
        if self._stream is not None and self._stream != stream:
            self._stream.synchronize()
            self.parts.clear()
        self._stream = stream
        return self._checked_attention(q, k, v, varlen, sizes, sink, group)

    def _checked_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        varlen: VarlenHandler,
        sizes: list[int],
        sink: torch.Tensor,
        group: Magi2ParallelGroup,
    ) -> torch.Tensor | None:
        from ...attention import ulysses_packed_attention_with_sink

        local, total = sizes[group.rank], sum(sizes)
        cu_q, cu_k, _, _ = varlen.resolved(total, total)
        ends_q, ends_k = cu_q.tolist()[1:], cu_k.tolist()[1:]
        if len(ends_q) != len(ends_k):
            raise ValueError("query and key cumulative-length arrays must contain the same batch count")
        layout = (group.group, q.device, tuple(sizes), tuple(ends_q), tuple(ends_k), sink.shape, sink.dtype)
        if self.layout != layout:
            self.parts.clear()
            self.layout, self.exact = layout, None
        if self.exact is False:
            return None
        if not self.parts:
            self.parts = [
                _Chunk(
                    start,
                    width,
                    q.new_empty((3, local * 4, width, 128)),
                    q.new_empty((3, total, width, 128)),
                    q.new_empty((local * 4, width, 128)),
                )
                for start, width in zip(accumulate(self.widths, initial=0), self.widths, strict=False)
            ]

        rank_sink = sink[:, group.rank * 6 : group.rank * 6 + 6]
        logits = rank_sink[0].float() if rank_sink.size(0) == 1 else torch.logsumexp(rank_sink.float(), dim=0)
        output = self._run(q, k, v, sizes, group.group, ends_q, ends_k, logits)
        if self.exact is None:
            reference = ulysses_packed_attention_with_sink(q, k, v, varlen, sizes, sink=sink, group=group)
            same = torch.tensor([int(torch.equal(output, reference))], dtype=torch.int32, device=q.device)
            dist.all_reduce(same, op=dist.ReduceOp.MIN, group=group.group)
            self.exact = bool(same.item())
            if not self.exact:
                logger.warning_once("MAGI-2 BSA overlap differs from unchunked attention, using the standard exchange")
                self.parts.clear()
            return reference
        return output

    def _run(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        sizes: list[int],
        group: dist.ProcessGroup | None,
        ends_q: list[int],
        ends_k: list[int],
        logits: torch.Tensor,
    ) -> torch.Tensor:
        local = [q.size(0)] * 4
        forward = []
        for part in self.parts:
            works = []
            for src, send, recv in zip((q, k, v), part.send, part.recv, strict=True):
                _stripe(src, send, part.start, part.width)
                works.append(
                    dist.all_to_all_single(
                        recv, send, output_split_sizes=sizes, input_split_sizes=local, group=group, async_op=True
                    )
                )
            forward.append(works)

        reverse = []
        for part, works in zip(self.parts, forward, strict=True):
            for work in works:
                work.wait()
            a, b, c = part.recv.unbind()
            out = full_block_attention(a, b, c, ends_q, ends_k, logits[part.start : part.start + part.width])
            work = dist.all_to_all_single(
                part.post, out, output_split_sizes=local, input_split_sizes=sizes, group=group, async_op=True
            )
            reverse.append((work, out))

        result = q.new_empty(q.shape)
        for part, (work, _send_owner) in zip(self.parts, reverse, strict=True):
            work.wait()
            _stripe(result, part.post, part.start, part.width, reverse=True)
        return result
