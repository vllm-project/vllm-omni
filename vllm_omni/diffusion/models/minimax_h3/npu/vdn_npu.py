# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend NPU paths for VDN-H3.

``torch_npu`` is imported inside the entry points, never at module import, so
this module can be imported on CPU and CUDA hosts. ``vdnh3.py`` dispatches here
only for NPU tensors; the CUDA/XPU/CPU paths are unchanged.

Every function is a pure tensor operation on the shapes ``vdnh3.py`` already
uses, so the eager implementations in that module remain the reference:

* :func:`delta_factors_npu` -- the FP32 DeltaNet transition/injection factors,
  with ``(I + A)^-1`` computed by a scaled Newton-Schulz iteration instead of
  a triangular solve. ``A`` is ``K^T diag(beta) K`` with ``beta > 0``, so
  ``M = I + A`` is SPD with eigenvalues in ``[1, min(||M||_F, ||M||_inf)]``.
* :func:`temporal_filter_npu` -- the five-tap zero-padded temporal filter as a
  depth-wise ``conv2d``.
* :func:`window_attention_npu` -- the VDN window executed as one BSND call per
  plan entry.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

# Newton-Schulz doubles the number of accurate digits per iteration; 14
# iterations with min(||M||_F, ||M||_inf) scaling reach the fp32 round-off
# floor across long-video frame token counts.
DEFAULT_INVERSE_ITERATIONS = 14


def enable_exact_fp32_conv() -> None:
    """Disable HF32 for conv kernels; the temporal filter relies on exact FP32."""
    if torch.npu.conv.allow_hf32:
        torch.npu.conv.allow_hf32 = False


def temporal_filter_npu(volume: torch.Tensor, taps: torch.Tensor) -> torch.Tensor:
    """Five-tap zero-padded temporal filter as a depth-wise ``conv2d``.

    ``volume`` is ``[F, C, H, W]`` and ``taps`` is ``[C, K]``, applied without
    flipping. The HF32 conv mode is disabled before the first call so the
    filter keeps FP32 accuracy.
    """
    enable_exact_fp32_conv()
    frames, channels, height, width = volume.shape
    taps_count = taps.shape[-1]
    flat = volume.reshape(frames, channels, height * width).permute(1, 0, 2).unsqueeze(0).float().contiguous()
    weight = taps.reshape(channels, 1, taps_count, 1).to(flat.dtype)
    out = F.conv2d(flat, weight, padding=(taps_count // 2, 0), groups=channels)
    return out[0].permute(1, 2, 0).reshape(frames, height, width, channels)


def require_exact_fp32(operation: str) -> None:
    """Require the process to keep HF32 matmuls disabled.

    ``ALLOW_MATMUL_HF32`` defaults to disabled on Ascend, but another component
    in the same process can enable it. Toggling it around one call is not
    reliable (the option is read when the kernel executes), so the VDN paths
    require the process setting to be off instead of silently losing precision.
    """
    if torch.npu.matmul.allow_hf32:
        raise RuntimeError(f"VDN {operation} requires torch.npu.matmul.allow_hf32=False")


def newton_schulz_inverse(matrix: torch.Tensor, iterations: int = DEFAULT_INVERSE_ITERATIONS) -> torch.Tensor:
    """Inverse of an SPD matrix batch in FP32 via scaled Newton-Schulz.

    ``matrix`` is ``[..., D, D]`` and is expected to be symmetric positive
    definite. The iteration is ``X <- X (2I - M X)`` with
    ``X0 = 2I / (1 + s)``, ``s = min(||M||_F, ||M||_inf)``. Since ``M = I + A``
    with ``A`` PSD, the spectrum lies in ``[1, s]`` and
    ``|1 - lambda X0| <= (s-1)/(s+1)``, which is the optimal scalar scaling for
    that bracket. The result is symmetrized to remove the fp32 asymmetry the
    product accumulates.
    """
    require_exact_fp32("Newton-Schulz inverse")
    eye = torch.eye(matrix.shape[-1], device=matrix.device, dtype=matrix.dtype)
    # M = I + A with A PSD: the smallest eigenvalue is at least 1, and the
    # largest is bounded by both the Frobenius norm and the max absolute row sum.
    inf_norm = matrix.abs().sum(-1).amax(-1, keepdim=True).unsqueeze(-1)
    frob_norm = torch.linalg.matrix_norm(matrix, ord="fro", keepdim=True)
    scale = torch.minimum(inf_norm, frob_norm).clamp_min(1.0)
    x = (2.0 / (1.0 + scale)) * eye
    two_i = 2.0 * eye
    for _ in range(iterations):
        x = x @ (two_i - matrix @ x)
    return 0.5 * (x + x.transpose(-1, -2))


def delta_factors_npu(
    a: torch.Tensor,
    b: torch.Tensor,
    alpha: torch.Tensor,
    *,
    iterations: int = DEFAULT_INVERSE_ITERATIONS,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_delta_factors`` on NPU: same outputs, Newton-Schulz inverse.

    ``a``, ``b`` are ``[F, H, D, D]`` fp32 and ``alpha`` is ``[F, H, D]``
    fp32, exactly what ``_frame_statistics`` produces. The scaling and
    broadcasting match the eager branch in ``vdnh3._delta_factors``.
    """
    eye = torch.eye(a.shape[-1], device=a.device, dtype=a.dtype)
    inverse = newton_schulz_inverse(a + eye, iterations)
    return alpha.unsqueeze(-1) * inverse, b @ inverse


def bsnd_attention_npu(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, softmax_scale: float
) -> torch.Tensor:
    import torch_npu

    return torch_npu.npu_fusion_attention(
        query.contiguous(),
        key.contiguous(),
        value.contiguous(),
        head_num=query.shape[2],
        input_layout="BSND",
        scale=float(softmax_scale),
        keep_prob=1.0,
    )[0]


def window_attention_npu(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    window,
    softmax_scale: float,
) -> torch.Tensor:
    """``vdnh3_attn.windowed_attention`` with ``npu_fusion_attention``."""
    from vllm_omni.diffusion.attention.backends.vdnh3_attn import windowed_attention

    return windowed_attention(query, key, value, window, lambda q, k, v: bsnd_attention_npu(q, k, v, softmax_scale))
