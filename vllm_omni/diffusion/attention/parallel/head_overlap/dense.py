# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Prepare fixed-split FA3 calls for dense Q and replicated prefix KV."""

from functools import partial

import torch

from ..ulysses_ce_overlap import PreparationError
from .packed import packed_backend


def bind_dense(query, key, value, output, scale=None, *, num_splits=1):
    backend = packed_backend()
    if backend is None:
        raise PreparationError("static head overlap requires FA3 varlen output binding")
    function, version = backend
    nq, nkv = query.shape[1], key.shape[1]
    cuq = torch.tensor([0, nq], device=query.device, dtype=torch.int32)
    cuk = torch.tensor([0, nkv], device=query.device, dtype=torch.int32)
    return partial(
        function,
        q=query.flatten(0, 1),
        k=key.flatten(0, 1),
        v=value.flatten(0, 1),
        cu_seqlens_q=cuq,
        cu_seqlens_k=cuk,
        max_seqlen_q=nq,
        max_seqlen_k=nkv,
        causal=False,
        softmax_scale=scale,
        num_splits=num_splits,
        out=output.flatten(0, 1),
        **version,
    )


class DenseAttention:
    def __init__(self, rows, heads, dim, device, scale):
        self.output = torch.empty((1, rows, heads, dim), dtype=torch.bfloat16, device=device)
        self.scale = scale

    def outputs(self, widths):
        flat, rows, dim = self.output.view(-1), self.output.shape[1], self.output.shape[3]
        offset, outputs = 0, []
        for width in widths:
            count = rows * width * dim
            outputs.append(flat[offset : offset + count].view(1, rows, width, dim))
            offset += count
        return tuple(outputs)

    def bind(self, query, key, value, output):
        return bind_dense(
            query, key, value, output, self.scale, num_splits=0 if query.shape[2] == self.output.shape[2] else 1
        )


def prepare_dense_attention(signature, workspace):
    if workspace.query_prefix:
        raise PreparationError("replicated queries require the prepared piecewise kernel")
    return DenseAttention(
        workspace.n * workspace.s, workspace.h // workspace.n, workspace.d, workspace.device, signature[5]
    )
