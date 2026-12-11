# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Prepare shared CE attention resources before graph capture."""

import torch

from ..ulysses_ce_overlap import CEOverlapUlysses, PreparationError, prepare_local


def canonical_strides(value):
    strides = list(value.stride())
    if len(value.shape) == 4 and value.shape[0] == 1:
        strides[0] = 0
    return tuple(strides)


def tensor_spec(value):
    return tuple(value.shape), canonical_strides(value), str(value.dtype), value.device.type


def prepare_plan(key, chunks: int, device, pg, control):
    """Prepare local buffers/kernels, agree allocation success, then connect.

    This agreement prevents a rank-local OOM from stranding peers in transport
    rendezvous. It never negotiates partitions or exchanges timing samples.
    """
    pool = None

    def prepare():
        nonlocal pool
        pool = CEOverlapUlysses(pg, device=device)
        _, qkv, joint, placement, *_ = key
        _, rows, heads, dim = qkv[0][0]
        direct_output = pool.n == 2 and key[7] is not None and type(key[7][0]) is int
        pool._configure(
            rows,
            heads,
            dim,
            chunks,
            torch.bfloat16,
            prefix=joint[1][0][1] if joint else 0,
            query_prefix=joint[0][0][1] if joint else 0,
            front=placement == "front",
            direct_output=direct_output,
            defer_rendezvous=True,
        )
        plans = (pool,)
        prepared_attention = None
        if len(key) > 7 and key[7] is not None and key[7][0] == "piecewise":
            from .piecewise import prepare_prefix_attention

            prepared_attention = prepare_prefix_attention(key, device)
            if prepared_attention is None:
                raise PreparationError("Piecewise prefix attention cannot run independently on this backend/layout")
        elif len(key) > 7 and key[7] is not None:
            from .packed import prepare_packed_attention

            prepared_attention = prepare_packed_attention(key, pool)
        if prepared_attention is None:
            from .dense import prepare_dense_attention

            prepared_attention = prepare_dense_attention(key, pool)
        for plan in plans:
            plan.prepared_attention = prepared_attention
            if prepared_attention is not None:
                plan.attention_outputs = prepared_attention.outputs(plan.widths)
                plan.attention_calls = tuple(
                    prepared_attention.bind(*inputs, output)
                    for inputs, output in zip(plan.inputs, plan.attention_outputs, strict=True)
                )
            from .staging import prepare_staging

            pitches = tuple(spec[1][1] for spec in qkv) + (tuple(spec[1][1] for spec in joint) if joint else (0, 0, 0))
            try:
                plan.staging = (prepare_staging(plan, pitches),)
                plan.self_inputs = []
            except torch.AcceleratorError:
                raise
            except Exception as exc:
                raise PreparationError(f"Could not compile local Ulysses staging: {exc}") from exc
        for event in (*pool.ev_attn, *pool.ev_in_done.values(), *pool.ev_out_done.values(), pool.ev_inputs):
            event.record()

    prepare_local(prepare, control)
    assert pool is not None
    pool.connect()
    pool.bind_flags()
    return pool
