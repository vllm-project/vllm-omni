# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

# ruff: noqa: N803, E741
"""Layer-level correctness & performance test for MoTRMSNorm.

Compares two equivalent computation paths:
  - Reference: 2x vLLM IR RMSNorm op + PyTorch index scatter/gather
    (ir.ops.rms_norm(x[text_idx], text_w) + ir.ops.rms_norm(x[vae_idx], vae_w))
  - Target:    1x MoTRMSNorm fused Triton kernel
    (mot_norm(x, text_indices, vae_indices))

Usage::
    pytest tests/diffusion/kernels/mot/test_mot_norm.py -v -s
"""

from __future__ import annotations

import time

import pytest
import torch
from vllm import ir
from vllm.config import VllmConfig, set_current_vllm_config

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.models.bagel.mot.mot_layernorm import MoTRMSNorm

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, *hardware_marks(res={"cuda": "L4"}, num_cards=1)]

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_EPS = 1e-6

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_indices(
    M: int,
    text_ratio: float,
    device: str = "cuda",
) -> tuple[torch.Tensor, torch.Tensor]:
    M_text = max(1, int(M * text_ratio))
    perm = torch.randperm(M, device=device)
    text_indices = perm[:M_text].sort().values
    vae_indices = perm[M_text:].sort().values
    return text_indices, vae_indices


def _benchmark(fn, warmup: int = 20, iters: int = 200) -> float:
    """Return mean latency in milliseconds."""
    for _ in range(warmup):
        fn()
    torch.accelerator.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        fn()
    torch.accelerator.synchronize()
    return (time.perf_counter() - t0) / iters * 1000.0


def _reference_forward(
    x: torch.Tensor,
    text_indices: torch.Tensor,
    vae_indices: torch.Tensor,
    text_weight: torch.Tensor,
    vae_weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Reference: index-gather -> 2x vLLM IR RMSNorm op -> scatter."""
    output = torch.empty_like(x)
    output[text_indices] = ir.ops.rms_norm(x[text_indices], text_weight, eps)
    output[vae_indices] = ir.ops.rms_norm(x[vae_indices], vae_weight, eps)
    return output


def _reference_forward_head_norm(
    x: torch.Tensor,
    text_indices: torch.Tensor,
    vae_indices: torch.Tensor,
    text_weight: torch.Tensor,
    vae_weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Reference for head_norm=True path.

    The MoT routing happens on token dimension while RMSNorm is applied
    independently on each head's last dimension.
    """
    output = torch.empty_like(x)
    hidden_size = x.shape[-1]
    output[text_indices] = ir.ops.rms_norm(
        x[text_indices].reshape(-1, hidden_size),
        text_weight,
        eps,
    ).reshape_as(x[text_indices])
    output[vae_indices] = ir.ops.rms_norm(
        x[vae_indices].reshape(-1, hidden_size),
        vae_weight,
        eps,
    ).reshape_as(x[vae_indices])
    return output


def _check_and_report(ref: torch.Tensor, mot: torch.Tensor, tag: str):
    """Compare outputs, print metrics, and assert correctness.

    Both ``ref`` and ``mot`` are in the original compute dtype (e.g. bf16).
    We upcast to fp32 solely for computing error metrics with higher
    arithmetic precision — the actual layer outputs remain bf16.
    """
    ref_hp = ref.float()
    mot_hp = mot.float()

    abs_err = (ref_hp - mot_hp).abs()
    max_abs = abs_err.max().item()

    denom = ref_hp.abs().clamp(min=1.0)
    max_rel = (abs_err / denom).max().item()

    cos_sim = (
        torch.nn.functional.cosine_similarity(
            ref_hp,
            mot_hp,
            dim=-1,
        )
        .min()
        .item()
    )

    print(f"\n  [{tag}]  max_abs={max_abs:.4e}  max_rel={max_rel:.4e}  min_cos_sim={cos_sim:.6f}")

    # RMSNorm is element-wise (no cross-element accumulation like GEMM),
    # so the error between two fp32-accumulating implementations should
    # be very small — well within bf16 rounding.
    assert cos_sim > 0.99, f"Cosine similarity too low: {cos_sim:.6f}"
    assert max_rel < 0.05, f"Max relative error too large: {max_rel:.4e}"


def _run_timing(
    ref_fn,
    mot_fn,
    tag: str,
    warmup: int = 20,
    iters: int = 200,
):
    """Benchmark both paths and print timing comparison."""
    ref_ms = _benchmark(ref_fn, warmup=warmup, iters=iters)
    mot_ms = _benchmark(mot_fn, warmup=warmup, iters=iters)
    speedup = ref_ms / mot_ms if mot_ms > 0 else float("inf")
    print(f"  [{tag}]  Ref(2x rms_norm): {ref_ms:.3f} ms  |  MoT(fused): {mot_ms:.3f} ms  |  Speedup: {speedup:.2f}x")


# =========================================================================
#  Test: MoTRMSNorm vs 2x vLLM rms_norm
# =========================================================================


@pytest.mark.parametrize(
    "M, hidden_size, text_ratio, dtype",
    [
        (2048, 3584, 0.01, torch.bfloat16),
        (8192, 3584, 0.01, torch.bfloat16),
        (2048, 128, 0.01, torch.bfloat16),
        (8192, 128, 0.01, torch.bfloat16),
        (2048, 3584, 0.01, torch.float16),
        (8192, 3584, 0.01, torch.float16),
    ],
    ids=[
        "M2048_H3584_layernorm_bf16",
        "M8192_H3584_layernorm_bf16",
        "M2048_H128_qknorm_bf16",
        "M8192_H128_qknorm_bf16",
        "M2048_H3584_layernorm_fp16",
        "M8192_H3584_layernorm_fp16",
    ],
)
def test_mot_rms_norm(M: int, hidden_size: int, text_ratio: float, dtype: torch.dtype):
    torch.manual_seed(42)

    # --- Build MoT layer ---
    mot_norm = MoTRMSNorm(hidden_size, eps=_EPS).cuda()
    with torch.no_grad():
        W_text = torch.randn(hidden_size, dtype=dtype, device="cuda")
        W_vae = torch.randn(hidden_size, dtype=dtype, device="cuda")
        mot_norm.weight.data.copy_(W_text)
        mot_norm.gen_weight.data.copy_(W_vae)

    # --- Build reference weights (same data) ---
    ref_text_weight = W_text.clone()
    ref_vae_weight = W_vae.clone()

    # --- Inputs ---
    x = torch.randn(M, hidden_size, dtype=dtype, device="cuda")
    text_idx, vae_idx = _make_indices(M, text_ratio)

    tag = f"RMSNorm M={M} H={hidden_size}"

    # vLLM's IR RMSNorm op may inspect global config; wrap in VllmConfig
    # context for safety.
    with set_current_vllm_config(VllmConfig()):
        # --- Correctness (also warms up Triton JIT) ---
        with torch.no_grad():
            ref = _reference_forward(
                x,
                text_idx,
                vae_idx,
                ref_text_weight,
                ref_vae_weight,
                _EPS,
            )
            mot_out = mot_norm(x, text_idx, vae_idx)

        _check_and_report(ref, mot_out, tag)

        # --- Performance ---
        with torch.no_grad():
            _run_timing(
                lambda: _reference_forward(
                    x,
                    text_idx,
                    vae_idx,
                    ref_text_weight,
                    ref_vae_weight,
                    _EPS,
                ),
                lambda: mot_norm(x, text_idx, vae_idx),
                tag,
            )


@pytest.mark.parametrize(
    "M, num_heads, head_dim, text_ratio",
    [
        (2048, 28, 128, 0.01),
    ],
    ids=[
        "M2048_NH28_HD128_qknorm_head_norm",
    ],
)
def test_mot_rms_norm_head_norm(
    M: int,
    num_heads: int,
    head_dim: int,
    text_ratio: float,
):
    torch.manual_seed(42)
    dtype = torch.bfloat16

    # --- Build MoT layer (head_norm path) ---
    mot_norm = MoTRMSNorm(head_dim, head_norm=True, eps=_EPS).cuda()
    with torch.no_grad():
        W_text = torch.randn(head_dim, dtype=dtype, device="cuda")
        W_vae = torch.randn(head_dim, dtype=dtype, device="cuda")
        mot_norm.weight.data.copy_(W_text)
        mot_norm.gen_weight.data.copy_(W_vae)

    # --- Build reference weights (same data) ---
    ref_text_weight = W_text.clone()
    ref_vae_weight = W_vae.clone()

    # --- Inputs ---
    x = torch.randn(M, num_heads, head_dim, dtype=dtype, device="cuda")
    text_idx, vae_idx = _make_indices(M, text_ratio)

    tag = f"RMSNorm(head_norm=True) M={M} NH={num_heads} HD={head_dim}"

    with set_current_vllm_config(VllmConfig()):
        # --- Correctness (also warms up Triton JIT) ---
        with torch.no_grad():
            ref = _reference_forward_head_norm(
                x,
                text_idx,
                vae_idx,
                ref_text_weight,
                ref_vae_weight,
                _EPS,
            )
            mot_out = mot_norm(x, text_idx, vae_idx)

        _check_and_report(ref, mot_out, tag)


# =========================================================================
#  Test: und-mode (text_indices=None) — degrades to standard RMSNorm
# =========================================================================


@pytest.mark.parametrize(
    "M, hidden_size, dtype",
    [
        (2048, 3584, torch.bfloat16),
        (2048, 3584, torch.float16),
        (2048, 128, torch.bfloat16),
    ],
    ids=["M2048_H3584_bf16", "M2048_H3584_fp16", "M2048_H128_bf16"],
)
def test_mot_rms_norm_und_mode(M: int, hidden_size: int, dtype: torch.dtype):
    """und-mode: text_indices=None should apply self.weight to all tokens (standard RMSNorm)."""
    torch.manual_seed(42)

    mot_norm = MoTRMSNorm(hidden_size, eps=_EPS).cuda()
    with torch.no_grad():
        W_text = torch.randn(hidden_size, dtype=dtype, device="cuda")
        mot_norm.weight.data.copy_(W_text)

    x = torch.randn(M, hidden_size, dtype=dtype, device="cuda")

    with set_current_vllm_config(VllmConfig()):
        with torch.no_grad():
            ref = ir.ops.rms_norm(x, W_text, _EPS)
            mot_out = mot_norm(x, text_indices=None, vae_indices=None)

    _check_and_report(ref, mot_out, f"RMSNorm und-mode M={M} H={hidden_size}")


# =========================================================================
#  Test: boundary cases (all-text, all-VAE)
# =========================================================================


@pytest.mark.parametrize(
    "boundary_mode",
    ["all_text", "all_vae"],
    ids=["all_text", "all_vae"],
)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
def test_mot_rms_norm_boundary(boundary_mode: str, dtype: torch.dtype):
    """Boundary: all tokens routed to one expert."""
    torch.manual_seed(42)
    M = 1024
    hidden_size = 3584

    mot_norm = MoTRMSNorm(hidden_size, eps=_EPS).cuda()
    with torch.no_grad():
        W_text = torch.randn(hidden_size, dtype=dtype, device="cuda")
        W_vae = torch.randn(hidden_size, dtype=dtype, device="cuda")
        mot_norm.weight.data.copy_(W_text)
        mot_norm.gen_weight.data.copy_(W_vae)

    x = torch.randn(M, hidden_size, dtype=dtype, device="cuda")
    all_indices = torch.arange(M, dtype=torch.long, device="cuda")
    empty_indices = torch.empty(0, dtype=torch.long, device="cuda")

    if boundary_mode == "all_text":
        text_idx, vae_idx = all_indices, empty_indices
        expected_weight = W_text
    else:
        text_idx, vae_idx = empty_indices, all_indices
        expected_weight = W_vae

    with set_current_vllm_config(VllmConfig()):
        with torch.no_grad():
            ref = ir.ops.rms_norm(x, expected_weight, _EPS)
            mot_out = mot_norm(x, text_idx, vae_idx)

    _check_and_report(ref, mot_out, f"RMSNorm boundary={boundary_mode} M={M}")


# =========================================================================
#  Test: int32 route indices must not wrap row offsets
# =========================================================================


@pytest.mark.parametrize(
    "head_norm",
    [False, True],
    ids=["layernorm", "qknorm"],
)
def test_mot_rms_norm_int32_row_idx_avoids_int32_offset_wrap(head_norm: bool):
    """int32 route indices with ``row_idx * stride >= 2**31`` must address the right row.

    The kernel widens ``program_id`` to int64 but historically used the loaded
    ``row_idx`` as-is: an int32 index tensor overflowed ``row_idx * stride`` to
    a negative offset once it passed 2**31 (issue #13114).
    """
    torch.manual_seed(42)
    dtype = torch.bfloat16
    EPS = _EPS

    if head_norm:
        num_heads, head_dim = 28, 128
        stride = num_heads * head_dim
    else:
        num_heads, head_dim = 1, 128
        stride = head_dim

    row = (2**31 + stride - 1) // stride  # first row whose element offset reaches 2**31 and wraps in int32
    num_tokens = row + 2

    # input + output footprints plus 1 GiB headroom for workspace/allocator effects
    needed = 2 * num_tokens * stride * torch.tensor([], dtype=dtype).element_size() + 2**30
    free, _ = torch.cuda.mem_get_info()
    if free < needed:
        pytest.skip(f"needs ~{needed / 2**30:.1f} GiB free device memory, only {free / 2**30:.1f} GiB available")

    x = torch.randn(num_tokens, num_heads, head_dim, dtype=dtype, device="cuda")
    x[row] = 3.0  # make the overflowing row's values unmistakable
    text_idx = torch.arange(0, 2, dtype=torch.int32, device="cuda")
    vae_idx = torch.arange(2, num_tokens, dtype=torch.int32, device="cuda")
    W_text = torch.randn(head_dim, dtype=dtype, device="cuda")
    W_vae = torch.randn(head_dim, dtype=dtype, device="cuda")

    mot_norm = MoTRMSNorm(head_dim, head_norm=head_norm, eps=EPS).cuda()
    with torch.no_grad():
        mot_norm.weight.data.copy_(W_text)
        mot_norm.gen_weight.data.copy_(W_vae)
        out = mot_norm(x, text_idx, vae_idx).view(num_tokens, num_heads, head_dim)

    def reference(r: int, weight: torch.Tensor) -> torch.Tensor:
        vals = x[r].float()
        inv_rms = 1.0 / torch.sqrt((vals * vals).mean(-1, keepdim=True) + EPS)
        return (vals * inv_rms * weight.float()).to(dtype)

    # non-overflowing text rows: matches reference for both the buggy and fixed
    # kernel, but keeps the test meaningful when only these rows are touched.
    torch.testing.assert_close(out[1].float(), reference(1, W_text).float(), atol=2e-2, rtol=2e-2)
    # the overflowing int32 row: the pre-fix kernel computed a negative/wrapped
    # element offset, i.e. read and wrote an illegal, out-of-bounds device
    # address, so this row's result was invalid without the int64 widening.
    torch.testing.assert_close(out[row].float(), reference(row, W_vae).float(), atol=2e-2, rtol=2e-2)
