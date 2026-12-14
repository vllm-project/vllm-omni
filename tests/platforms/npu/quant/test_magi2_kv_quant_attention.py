# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Real A5 kernels: MAGI-2 8-bit attention routes (``kv_dtype``).

``--diffusion-kv-cache-dtype`` routes MAGI-2's packed varlen attention
(learned sinks, CFG segments) onto one of three model-local 8-bit paths in
``layers/npu/attention_ops.py``: the fused MXFP8 recipe (seeded
Walsh-Hadamard Q/K rotation, per-32 E8M0 scales, FIA v2 quant modes 6/6/8)
or a decomposed attention whose two matmuls run on the MXFP8 / INT8
quantized-GEMM kernels. These tests pin the numerics of every route
against the fp32 reference AND the BF16 fused route across segment shapes
that exercise the 64-row alignment padding (unaligned, multi-segment,
tiny segments) plus GQA head repeats on the decomposed path.

Hardware context (validated 2026-12-04 on 950PR / CANN 9.2.1 / torch_npu
2.10.0.post4): the value MX scale blocks are 64 rows and may not straddle
segments (EZ0009 rejects valueAntiquantScale [ceil(T/64),N,D,2] otherwise)
— the padding therefore aligns to 64; pad rows are all-zero so the LSE
correction ``exp(lse_true) = exp(lse_padded) - n_pad`` is exact and no
output rescale is needed. The sibling fused-op pseudo-quant routes
(fp8 q/k/v; int8 k/v with BF16 query) stay rejected for these shapes and
are pinned in ``test_magi2_w4a8_mx.py``.
"""

from __future__ import annotations

import pytest
import torch

from tests.helpers.mark import hardware_marks

pytestmark = [
    pytest.mark.advanced_model,
    pytest.mark.diffusion,
    *hardware_marks(res={"npu": "A5"}, num_cards=1),
]

torch_npu = pytest.importorskip("torch_npu")

from vllm_omni.diffusion.models.magi2.layers.native import (  # noqa: E402
    attention_ops as native_attention_ops,
)
from vllm_omni.diffusion.models.magi2.layers.npu import (  # noqa: E402
    attention_ops as npu_attention_ops,
)

# Relative-error ceilings measured on 950PR (seed 7, mag 0.3, fp32
# reference): the fused MXFP8 and decomposed MXFP8 routes land at
# ~0.040-0.048 (the BF16 fused route itself sits at ~0.002), the INT8 GEMM
# route at ~0.010. Relative error is the asserted metric; cosine on large
# flattened vectors drifts past 1.0 by ~1e-3 in fp32 and is not asserted.
_MX_REL_LIMIT = 0.06
_INT8_REL_LIMIT = 0.02


def _make_inputs(seg_lens: list[int], *, heads: int = 24, kv_heads: int | None = None, seed: int = 7):
    torch.manual_seed(seed)
    kv_heads = kv_heads or heads
    cu = torch.tensor([0, *torch.tensor(seg_lens).cumsum(0).tolist()], dtype=torch.int64)
    tokens = int(cu[-1])
    dim = 128
    q = (torch.randn(tokens, heads, dim, dtype=torch.bfloat16, device="npu") * 0.3).contiguous()
    k = (torch.randn(tokens, kv_heads, dim, dtype=torch.bfloat16, device="npu") * 0.3).contiguous()
    v = (torch.randn(tokens, kv_heads, dim, dtype=torch.bfloat16, device="npu") * 0.3).contiguous()
    sink = torch.randn(1, heads, dtype=torch.float32) * 0.5
    return q, k, v, cu, sink


def _fp32_reference(q, k, v, cu, sink):
    return native_attention_ops.torch_varlen_attention_with_sink(
        q.cpu(), k.cpu(), v.cpu(), cu_seqlens_q=cu, cu_seqlens_k=cu, sink=sink
    ).float()


def _run_route(method: str | None, q, k, v, cu, sink):
    return npu_attention_ops.varlen_attention_with_sink(
        q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, sink=sink, kv_dtype=method
    )


def _rel_error(reference: torch.Tensor, got: torch.Tensor) -> float:
    ref = reference.reshape(-1)
    out = got.float().cpu().reshape(-1)
    assert bool(torch.isfinite(out).all())
    return ((ref - out).norm() / ref.norm()).item()


@pytest.mark.parametrize(
    "seg_lens",
    [
        [3008, 1808],  # already 64-aligned: no padding
        [3000, 1800],  # unaligned CFG pair (the serving shape family)
        [1000, 777, 2049],  # three segments, two unaligned boundaries
        [33, 1],  # tiny segments: padding dominates the storage
    ],
    ids=["aligned", "unaligned", "three-segs", "tiny"],
)
@pytest.mark.parametrize("method", ["mxfp8", "fp8", "int8"])
def test_kv_quant_compute_routes_match_fp32(method: str, seg_lens: list[int]) -> None:
    """Every 8-bit route stays within its measured error band vs fp32."""

    q, k, v, cu, sink = _make_inputs(seg_lens)
    reference = _fp32_reference(q, k, v, cu, sink)
    limit = _INT8_REL_LIMIT if method == "int8" else _MX_REL_LIMIT
    rel = _rel_error(reference, _run_route(method, q, k, v, cu, sink))
    assert rel < limit, f"{method} route rel error {rel:.4f} exceeds {limit} for segments {seg_lens}"


@pytest.mark.parametrize("method", ["mxfp8", "fp8", "int8"])
def test_kv_quant_compute_routes_match_bf16_fused(method: str) -> None:
    """The 8-bit routes track the validated BF16 fused-op baseline."""

    q, k, v, cu, sink = _make_inputs([3000, 1800])
    bf16 = _run_route(None, q, k, v, cu, sink).float().cpu()
    rel = _rel_error(bf16, _run_route(method, q, k, v, cu, sink))
    assert rel < _MX_REL_LIMIT, f"{method} vs BF16 fused rel error {rel:.4f}"


def test_mxfp8_padding_is_exact() -> None:
    """Unaligned input through the padding path == aligned input, no pads.

    Slices the same underlying tokens into 64-aligned vs unaligned segment
    lists: the zero-pad + LSE correction must make both land in the same
    error band as the aligned call (regression: a nonzero V filler injected
    ``n_pad * v_filler / Z`` for ~15% rel error before the fix).
    """

    q, k, v, cu, _ = _make_inputs([3008, 1808])
    sink = torch.randn(1, 24, dtype=torch.float32) * 0.5
    reference = _fp32_reference(q, k, v, cu, sink)
    rel_aligned = _rel_error(reference, _run_route("mxfp8", q, k, v, cu, sink))

    # Same tokens, unaligned cut at 3000/4800: the trailing 16 rows fall
    # outside every segment, so slice them off before comparing.
    cu_shift = torch.tensor([0, 3000, 4800], dtype=torch.int64)
    q_shift, k_shift, v_shift = (t[:4800] for t in (q, k, v))
    reference_shift = _fp32_reference(q_shift, k_shift, v_shift, cu_shift, sink)
    rel_shift = _rel_error(reference_shift, _run_route("mxfp8", q_shift, k_shift, v_shift, cu_shift, sink))

    assert abs(rel_aligned - rel_shift) < 0.01, (
        f"padding changed the error band: aligned {rel_aligned:.4f} vs padded {rel_shift:.4f}"
    )
    assert rel_shift < _MX_REL_LIMIT


def test_mxfp8_route_is_deterministic() -> None:
    """Repeated calls (fresh quantization each step) agree bit-for-bit."""

    q, k, v, cu, sink = _make_inputs([1000, 777])
    first = _run_route("mxfp8", q, k, v, cu, sink)
    second = _run_route("mxfp8", q, k, v, cu, sink)
    assert torch.equal(first, second)


def test_int8_decomposed_route_handles_gqa() -> None:
    """The decomposed GEMM path repeats KV heads onto the query axis."""

    q, k, v, cu, sink = _make_inputs([1000, 777], heads=24, kv_heads=6)
    reference = _fp32_reference(q, k, v, cu, sink)
    rel = _rel_error(reference, _run_route("int8", q, k, v, cu, sink))
    assert rel < _INT8_REL_LIMIT, f"int8 GQA rel error {rel:.4f}"
