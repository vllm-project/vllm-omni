# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Fused four-stream MAGI-2 mHC post-processing for Ascend."""

from __future__ import annotations

import os
from functools import cache

import torch
import torch_npu
from vllm.triton_utils import HAS_TRITON, triton

# Vendor-op capability is a property of the installed CANN build, not of the
# runtime call: probe it once so callers can keep the unfused path when the op
# is missing instead of failing on the first fused invocation.
HAS_ADD_RMS_NORM_CAST = hasattr(torch_npu, "npu_add_rms_norm_cast")

from vllm_omni.diffusion.layers.mhc import (
    _FAILED_MHC_KERNELS,
    _cache_mhc_kernel_failure,
    _is_mhc_oom_error,
    _mhc_kernel_key,
    sinkhorn_knopp,
)

from ...common_layers import MHCFusedPre, MHCTensorTuple
from ..native.mhc import MHCHandler as NativeMHCHandler

@cache
def triton_ascend_ready() -> bool:
    if not HAS_TRITON:
        return False
    try:
        return triton.runtime.driver.active.get_current_target().backend in ("npu", "ascend")
    except (AttributeError, ImportError, OSError, RuntimeError):
        return False


def is_contiguous_nd(tensor: torch.Tensor) -> bool:
    # torch_npu can report contiguous tensors with blocked physical storage.
    return tensor.is_contiguous() and torch_npu.get_npu_format(tensor) == 2


def try_mhc_post_op(
    streams: torch.Tensor,
    branch_output: torch.Tensor,
    post_coefficients: torch.Tensor,
    residual_matrix: torch.Tensor,
) -> torch.Tensor | None:
    tensors = (streams, branch_output, post_coefficients, residual_matrix)
    device = streams.device
    if (
        device.type != "npu"
        or torch.compiler.is_compiling()
        or torch.is_autocast_enabled(device.type)
        or (torch.is_grad_enabled() and any(t.requires_grad for t in tensors))
        or streams.ndim != 3
        or streams.shape[1] != 4
        or streams.numel() == 0
        or branch_output.shape != (streams.shape[0], streams.shape[2])
        or post_coefficients.shape != streams.shape[:2]
        or residual_matrix.shape != (streams.shape[0], 4, 4)
        or streams.dtype not in (torch.bfloat16, torch.float16)
        or any(t.dtype != streams.dtype for t in tensors)
        or not all(is_contiguous_nd(t) for t in tensors)
    ):
        return None

    failure_key = _mhc_kernel_key(streams, "magi2_npu_op_mhc_post")
    if failure_key in _FAILED_MHC_KERNELS:
        return None

    # npu_mhc_post consumes fp32 hRes/hPost; upcast the out_dtype-rounded coefficients exactly.
    # The op contracts h_res[input, output] with streams, so transpose MAGI-2's [output, input] layout.
    h_res = residual_matrix.float().transpose(-2, -1).contiguous()
    h_post = post_coefficients.float()
    try:
        return torch_npu.npu_mhc_post(streams, h_res, branch_output, h_post)
    except Exception as error:
        if _is_mhc_oom_error(error):
            raise
        _cache_mhc_kernel_failure(failure_key, error)
        return None



def _post_residual_shapes_ok(post_logits, residual_logits, alpha_post, bias_post, alpha_residual, bias_residual) -> bool:
    """Shape/stride guards shared by the split post-residual paths."""
    return (
        post_logits.ndim == 2
        and post_logits.shape[1] == 4
        and post_logits.shape[0] > 0
        and post_logits.stride(1) == 1
        and residual_logits.shape == (post_logits.shape[0], 4, 4)
        and residual_logits.stride()[1:] == (4, 1)
        and alpha_post.numel() == 1
        and alpha_residual.numel() == 1
        and bias_post.shape == (4,)
        and bias_residual.shape == (4, 4)
        and bias_post.is_contiguous()
        and bias_residual.is_contiguous()
    )


def try_mhc_sinkhorn(
    gated: torch.Tensor,
    *,
    iterations: int,
    epsilon: float,
) -> torch.Tensor | None:
    """Run the Sinkhorn projection through ``torch_npu.npu_mhc_sinkhorn``.

    The op consumes FP32 gated logits ``[T, 4, 4]`` and applies ``exp(x - amax)``
    plus row/column normalization internally, matching ``sinkhorn_knopp``.
    """
    if (
        gated.device.type != "npu"
        or torch.compiler.is_compiling()
        or torch.is_autocast_enabled(gated.device.type)
        or (torch.is_grad_enabled() and gated.requires_grad)
        or gated.dtype != torch.float32
        or gated.ndim != 3
        or gated.shape[1:] != (4, 4)
        or gated.shape[0] == 0
        or not 1 <= iterations <= 100
        or not is_contiguous_nd(gated)
    ):
        return None

    failure_key = _mhc_kernel_key(gated, "magi2_npu_op_mhc_sinkhorn")
    if failure_key in _FAILED_MHC_KERNELS:
        return None

    try:
        # The CANN op starts its iteration with softmax(dim=-1) (row-wise),
        # while sinkhorn_knopp normalizes columns first (sum over dim=-2).
        # Transposing input/output aligns the first normalization direction.
        # eps must be 0: sinkhorn_knopp adds eps=1e-12 to O(1) sums, which
        # rounds away in fp32 (a no-op), but the op applies eps differently
        # (empirically an entry clamp), where 1e-12 is significant and
        # catastrophic on real value ranges (gated absmax 10-42, many
        # near-zero column sums). Calibrated on 384 real gated matrices:
        # transpose + eps=0 -> bf16 mismatch 5.7e-4 overall (fp32-noise
        # level); direct call with eps=1e-12 -> 76% mismatch.
        gated_t = gated.transpose(-1, -2).contiguous()
        result_t = torch_npu.npu_mhc_sinkhorn(
            gated_t,
            eps=0.0,
            num_iters=int(iterations),
            out_flag=0,
        )[0]
        # Contiguity matters downstream: hyper_connect's try_mhc_post_op
        # guard rejects non-contiguous residual_matrix, which would silently
        # disable the aclnnMhcPost write-back fusion.
        return result_t.transpose(-1, -2).contiguous()
    except Exception as error:
        if _is_mhc_oom_error(error):
            raise
        _cache_mhc_kernel_failure(failure_key, error)
        return None


def try_mhc_post_residual_split(
    post: MHCTensorTuple,
    residual: MHCTensorTuple,
    *,
    scale: float,
    iterations: int,
    epsilon: float,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Eager gating, then SK-op Sinkhorn projection.

    Enabled with ``MAGI2_NPU_MHC_SINKHORN=1``. The op stage falls back to its
    eager equivalent when unavailable, so this never hard-fails; it returns
    ``None`` only when the tensors are ineligible.
    """
    alpha_post, bias_post, post_logits = post
    alpha_residual, bias_residual, residual_logits = residual
    device = post_logits.device
    tensors = (post_logits, residual_logits, alpha_post, bias_post, alpha_residual, bias_residual)

    if (
        device.type != "npu"
        or torch.compiler.is_compiling()
        or torch.is_autocast_enabled(device.type)
        or (torch.is_grad_enabled() and any(t.requires_grad for t in tensors))
        or post_logits.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        or any(t.dtype != post_logits.dtype for t in tensors)
        or not _post_residual_shapes_ok(post_logits, residual_logits, alpha_post, bias_post, alpha_residual, bias_residual)
    ):
        return None

    # Eager gate, verbatim from MHCPostResidual.forward_native.
    post = 2.0 * torch.sigmoid(alpha_post * scale * post_logits + bias_post.unsqueeze(0))
    gated = alpha_residual * scale * residual_logits.float() + bias_residual.unsqueeze(0).float()

    # Stage 2: Sinkhorn projection (SK op, falling back to the eager
    # iteration when the op is unavailable).
    residual = try_mhc_sinkhorn(gated, iterations=iterations, epsilon=epsilon)
    if residual is not None:
        return post.to(out_dtype), residual.to(out_dtype)
    return post.to(out_dtype), sinkhorn_knopp(gated, iterations, epsilon).to(out_dtype)


def try_mhc_pre_op(
    streams: torch.Tensor,
    phi: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    gamma: torch.Tensor,
    *,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """Run RMSNorm + mHC projection + all three gate stages via ``torch_npu.mhc_pre``.

    Replaces 18 eager device kernels per branch (the "mHC Pre" block plus the
    post/residual gate slices of "Post 系数和指数矩阵"): the op consumes the same
    single ``[T, 24]`` projection internally and emits

    - ``hin``  ``[T, H]``       bf16, pre-gated stream mix (``apply_pre`` result)
    - ``hpost`` ``[T, 4]``      fp32, post coefficients (``2*sigmoid`` gating applied)
    - ``hres``  ``[T, 4, 4]``   fp32, gated residual logits (linear gating applied,
      direct ``try_mhc_sinkhorn`` input)

    Calibration (2026-12-11, random data, NPU6): the op's gate formulas match the
    native math bitwise (hpre 1.8e-7, hpost 3.6e-7, hres 7.2e-7) when ``alpha`` is
    pre-multiplied by ``matmul_scale`` — the op does NOT apply the scale itself.
    ``bias`` is passed unscaled, matching the native formula. ``hc_eps`` uses 0.0
    for the same reason ``npu_mhc_sinkhorn`` requires eps=0 (the op applies eps as
    an entry clamp; the native gating math has no epsilon at all).

    Returns ``None`` when ineligible (caller falls back to the eager chain).
    """
    if (
        streams.device.type != "npu"
        or torch.compiler.is_compiling()
        or torch.is_autocast_enabled(streams.device.type)
        or (torch.is_grad_enabled() and any(t.requires_grad for t in (streams, phi, alpha, bias, gamma)))
        or streams.ndim != 3
        or streams.shape[1:] != (4, gamma.shape[1])
        or streams.shape[0] == 0
        or streams.dtype != torch.bfloat16
        or phi.dtype != torch.float32
        or phi.shape != (bias.shape[0], streams.shape[1] * streams.shape[2])
        or alpha.shape != (3,)
        or bias.shape != (streams.shape[1] * 2 + streams.shape[1] ** 2,)
        or gamma.dtype != torch.float32
        or gamma.shape != (streams.shape[1], streams.shape[2])
        or not is_contiguous_nd(streams)
        or not is_contiguous_nd(phi)
        or not all(is_contiguous_nd(t) for t in (alpha, bias, gamma))
    ):
        return None

    failure_key = _mhc_kernel_key(streams, "magi2_npu_op_mhc_pre")
    if failure_key in _FAILED_MHC_KERNELS:
        return None

    # Real-input calibration showed that random-data calibration missed both
    # the sinkhorn transpose/eps semantics and may hide pre-op quirks; the
    # shipped guards below were calibrated against real dumps before this
    # fusion was trusted numerically.
    try:
        result = torch_npu.npu_mhc_pre(
            streams,
            phi,
            alpha,
            bias,
            gamma=gamma,
            norm_eps=norm_eps,
            hc_eps=0.0,
            out_flag=0,
        )
        # out_flag=0 populates (hin, hpost, hres); the op may return the full
        # 6-tuple with the debug slots set to None depending on the build.
        hin, hpost, hres = result[0], result[1], result[2]
    except Exception as error:
        if _is_mhc_oom_error(error):
            raise
        _cache_mhc_kernel_failure(failure_key, error)
        return None
    return hin, hpost, hres


class MHCHandler(NativeMHCHandler):
    """Dispatch MAGI-2 PostResidual to opt-in Ascend kernels or torch_npu mHC ops."""

    def compute_logits_fused(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
        phi_scaled: torch.Tensor,
        eps: float,
        ones: torch.Tensor,
    ) -> tuple[MHCTensorTuple, torch.Tensor]:
        """NPU fused add+RMSNorm+cast.

        ``npu_add_rms_norm_cast`` computes ``rms_norm(x1 + x2)`` with a unit
        gamma in one op (fp32 internally), replacing the eager square/mean/rsqrt
        chain in ``NativeMHCHandler.compute_logits_fused``. Gated by
        ``MAGI2_NPU_ADD_RMS_NORM_CAST`` (opt-in, default off; set ``1`` to
        enable, otherwise fall back to the native eager chain).
        """
        if (
            x1.device.type != "npu"
            or not HAS_ADD_RMS_NORM_CAST
            or os.environ.get("MAGI2_NPU_ADD_RMS_NORM_CAST", "0").strip().lower()
            not in ("1", "true", "yes", "on")
        ):
            return super().compute_logits_fused(x1, x2, phi_scaled, eps, ones)
        self._check_fused_operands(x1, x2, phi_scaled)
        flat1 = x1.reshape(x1.shape[0], -1)
        flat2 = x2.reshape(x2.shape[0], -1)
        y1, _, _, x_sum = torch_npu.npu_add_rms_norm_cast(flat1, flat2, ones, eps)
        fused = y1.to(self.dtype) @ phi_scaled
        return self._split_logits(fused), x_sum.view(x1.shape)

    def try_pre_op(
        self,
        streams: torch.Tensor,
        *,
        phi: torch.Tensor,
        alphas: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        biases: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        gamma: torch.Tensor,
        norm_eps: float,
    ) -> MHCFusedPre | None:
        """Fused mHC pre stage (``MAGI2_NPU_MHC_PRE=1``), only for single-gamma layers.

        ``alphas`` are the raw ``mhc_alpha_{pre,post,res}`` parameters; the
        ``matmul_scale`` fold happens here so the op's unscaled gate math matches
        the native ``alpha * scale * logits + bias`` formulas.
        """
        if os.environ.get("MAGI2_NPU_MHC_PRE", "0").lower() not in ("1", "true"):
            return None
        # The bmm stream-contraction path reorders the GEMM reduction; the op
        # only replicates the plain `normed @ phi` formulation.
        if self.fp32_stream_contractions:
            return None
        alpha_pre, alpha_post, alpha_res = alphas
        bias_pre, bias_post, bias_res = biases
        streams_dim = streams.shape[2]
        alpha_scaled = torch.cat([alpha_pre.reshape(1), alpha_post.reshape(1), alpha_res.reshape(1)])
        alpha_scaled = alpha_scaled * self.matmul_scale
        bias24 = torch.cat([bias_pre.reshape(-1), bias_post.reshape(-1), bias_res.reshape(-1)])
        output = try_mhc_pre_op(
            streams,
            phi,
            alpha_scaled.contiguous(),
            bias24.contiguous(),
            gamma,
            norm_eps=norm_eps,
        )
        if output is None:
            return None
        hin, hpost, hres = output
        return MHCFusedPre(branch_input=hin, post_coefficients=hpost, gated_residual=hres)

    def compute_post_residual_from_gates(
        self,
        post_coefficients: torch.Tensor,
        gated_residual: torch.Tensor,
        *,
        out_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Assemble the post/residual pair from ``npu_mhc_pre`` outputs.

        Both arrive with gating already applied by the op, so only the Sinkhorn
        projection remains. Honors ``MAGI2_NPU_MHC_SINKHORN`` like the split
        path; the gate stage is moot here (the op gated already).
        """
        residual = None
        if (
            not torch.compiler.is_compiling()
            and os.environ.get("MAGI2_NPU_MHC_SINKHORN", "0").strip().lower() in ("1", "true", "yes", "on")
        ):
            residual = try_mhc_sinkhorn(
                gated_residual,
                iterations=self.sinkhorn_iterations,
                epsilon=self.sinkhorn_epsilon,
            )
        if residual is None:
            residual = sinkhorn_knopp(gated_residual, self.sinkhorn_iterations, self.sinkhorn_epsilon)
        return post_coefficients.to(out_dtype), residual.to(out_dtype)

    def compute_post_residual(
        self,
        post: MHCTensorTuple,
        residual: MHCTensorTuple,
        *,
        out_dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not torch.compiler.is_compiling():
            # Two-stage split: eager gating, then SK-op Sinkhorn.
            if os.environ.get("MAGI2_NPU_MHC_SINKHORN", "0").strip().lower() in ("1", "true", "yes", "on"):
                output = try_mhc_post_residual_split(
                    post,
                    residual,
                    scale=self.matmul_scale,
                    iterations=self.sinkhorn_iterations,
                    epsilon=self.sinkhorn_epsilon,
                    out_dtype=out_dtype,
                )
                if output is not None:
                    return output
        return super().compute_post_residual(post, residual, out_dtype=out_dtype)


    def hyper_connect(
        self,
        residual_streams: torch.Tensor,
        branch_output: torch.Tensor,
        post_coefficients: torch.Tensor,
        residual_matrix: torch.Tensor,
    ) -> torch.Tensor:
        if not torch.compiler.is_compiling() and os.environ.get("MAGI2_NPU_MHC_POST", "0").lower() in ("1", "true"):
            self._check_multi(residual_streams)
            output = try_mhc_post_op(residual_streams, branch_output, post_coefficients, residual_matrix)
            if output is not None:
                return output
        return super().hyper_connect(residual_streams, branch_output, post_coefficients, residual_matrix)


__all__ = ["MHCHandler"]
