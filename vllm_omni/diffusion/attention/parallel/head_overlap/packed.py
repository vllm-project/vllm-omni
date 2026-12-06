# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Prepare canonical packed FA3 metadata and reusable head-group outputs."""

from __future__ import annotations

from collections.abc import Callable
from functools import partial
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from ..ulysses_ce_overlap import CEOverlapUlysses


def packed_backend() -> tuple[Callable[..., object], dict[str, int]] | None:
    from ...backends.utils.fa import flash_attn_varlen_func, vllm_varlen_version_kwargs

    version = vllm_varlen_version_kwargs(flash_attn_varlen_func)
    if flash_attn_varlen_func is None or version != {"fa_version": 3}:
        return None
    return flash_attn_varlen_func, version


def prepare_packed_attention(signature: tuple, workspace: CEOverlapUlysses) -> PackedAttention | None:
    backend = packed_backend()
    if backend is None:
        return None
    function, version = backend
    valid, _ = signature[7]
    rows, heads, dim = workspace.n * workspace.s, workspace.h // workspace.n, workspace.d
    head_offset = workspace.rank * heads if workspace.direct_output else None
    if workspace.direct_output:
        # SP2's two output-row regions replace the old output slot AND FA3
        # scratch, preserving the total buffer size and removing local copies.
        output = workspace.output_table
    else:
        needed = rows * heads * dim
        if workspace.packed_output is None or workspace.packed_output.numel() < needed:
            workspace.packed_output = torch.empty(needed, device=workspace.device, dtype=torch.bfloat16)
        output = workspace.packed_output[:needed].view(1, rows, heads, dim)
    # Eligibility admits only the producer's canonical [real, pad] document
    # layout. Preserve both documents, including when valid == total rows.
    lengths = [0, valid, rows] if valid < rows else [0, rows]
    cu = torch.tensor(lengths, dtype=torch.int32, device=workspace.device)
    return PackedAttention(output, cu, valid, signature[5], function, version, head_offset=head_offset)


class PackedAttention:
    def __init__(
        self,
        output: torch.Tensor,
        cu: torch.Tensor,
        valid: int,
        scale: float | None,
        function: Callable[..., object],
        version: dict[str, int],
        *,
        head_offset: int | None = None,
    ) -> None:
        self.output, self.cu, self.valid, self.scale = output, cu, valid, scale
        self.function, self.version = function, version
        self.head_offset = head_offset

    def outputs(self, widths: tuple[int, ...]) -> tuple[torch.Tensor, ...]:
        result: list[torch.Tensor] = []
        if self.head_offset is not None:
            first = self.head_offset
            for width in widths:
                result.append(self.output[:, :, first : first + width])
                first += width
            return tuple(result)
        # Other topologies retain contiguous group scratch. Candidate
        # partitions reuse the same flat storage serially.
        flat = self.output.view(-1)
        rows, dim = self.output.shape[1], self.output.shape[3]
        offset = 0
        for width in widths:
            length = rows * width * dim
            result.append(flat[offset : offset + length].view(1, rows, width, dim))
            offset += length
        return tuple(result)

    def bind(
        self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, output: torch.Tensor
    ) -> Callable[[], object]:
        # Small head groups can trigger split-K even when the native full-head
        # call uses one reduction. Keep that reduction stable while exploring;
        # a partition that loses parallelism still has to beat native attention.
        return partial(
            self.function,
            q=query.flatten(0, 1),
            k=key.flatten(0, 1),
            v=value.flatten(0, 1),
            cu_seqlens_q=self.cu,
            cu_seqlens_k=self.cu,
            max_seqlen_q=self.valid,
            max_seqlen_k=self.valid,
            causal=False,
            softmax_scale=self.scale,
            num_splits=1,
            out=output.flatten(0, 1),
            **self.version,
        )
