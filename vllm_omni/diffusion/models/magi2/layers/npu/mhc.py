# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Fused four-stream MAGI-2 mHC post-processing for Ascend."""

from __future__ import annotations

import os

import torch
import torch_npu
from vllm.triton_utils import tl, triton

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
from .swiglu7 import is_contiguous_nd, triton_ascend_ready

_SINKHORN_DUMP_COUNT = 0


@triton.jit
def _mhc_post_residual_npu_kernel(
    post_ptr,
    residual_ptr,
    alpha_post_ptr,
    bias_post_ptr,
    alpha_residual_ptr,
    bias_residual_ptr,
    post_out_ptr,
    residual_out_ptr,
    tokens,
    post_stride,
    residual_stride,
    scale,
    epsilon,
    ITERATIONS: tl.constexpr,
    BLOCK_T: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    valid = token < tokens
    stream = tl.arange(0, 4)
    matrix_offset = stream[:, None] * 4 + stream[None, :]

    post = tl.load(post_ptr + token[:, None] * post_stride + stream[None, :], mask=valid[:, None], other=0)
    alpha_post = tl.load(alpha_post_ptr)
    bias_post = tl.load(bias_post_ptr + stream)
    post = 2.0 * tl.sigmoid(alpha_post * scale * post + bias_post[None, :])

    matrix = tl.load(
        residual_ptr + token[:, None, None] * residual_stride + matrix_offset[None, :, :],
        mask=valid[:, None, None],
        other=0,
    )
    alpha_residual = tl.load(alpha_residual_ptr)
    bias_residual = tl.load(bias_residual_ptr + matrix_offset)
    matrix = alpha_residual * scale * matrix + bias_residual[None, :, :]

    # Match the native global amax, including propagation of any NaN for a token.
    nan_count = tl.sum(tl.sum((matrix != matrix).to(tl.int32), axis=2), axis=1)
    maximum = tl.max(tl.max(matrix, axis=2), axis=1)
    maximum = tl.where(nan_count > 0, float("nan"), maximum)
    matrix = tl.exp(matrix - maximum[:, None, None])
    for _ in range(ITERATIONS):
        matrix = matrix / (tl.sum(matrix, axis=1)[:, None, :] + epsilon)
        matrix = matrix / (tl.sum(matrix, axis=2)[:, :, None] + epsilon)

    tl.store(
        post_out_ptr + token[:, None] * 4 + stream[None, :],
        post.to(post_out_ptr.dtype.element_ty),
        mask=valid[:, None],
    )
    tl.store(
        residual_out_ptr + token[:, None, None] * 16 + matrix_offset[None, :, :],
        matrix.to(residual_out_ptr.dtype.element_ty),
        mask=valid[:, None, None],
    )


def try_mhc_post_residual(
    post: MHCTensorTuple,
    residual: MHCTensorTuple,
    *,
    scale: float,
    iterations: int,
    epsilon: float,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    alpha_post, bias_post, post_logits = post
    alpha_residual, bias_residual, residual_logits = residual
    tensors = (post_logits, residual_logits, alpha_post, bias_post, alpha_residual, bias_residual)
    device = post_logits.device

    # MAGI-2 splits a [T, 24] projection into views, so the token strides may be greater than 4 and 16.
    if (
        device.type != "npu"
        or torch.compiler.is_compiling()
        or (torch.is_grad_enabled() and any(t.requires_grad for t in tensors))
        or post_logits.ndim != 2
        or post_logits.shape[1] != 4
        or post_logits.shape[0] == 0
        or post_logits.stride(1) != 1
        or residual_logits.shape != (post_logits.shape[0], 4, 4)
        or residual_logits.stride()[1:] != (4, 1)
        or alpha_post.numel() != 1
        or alpha_residual.numel() != 1
        or bias_post.shape != (4,)
        or bias_residual.shape != (4, 4)
        or not bias_post.is_contiguous()
        or not bias_residual.is_contiguous()
        or not isinstance(iterations, int)
        or not 0 <= iterations <= 64
        or out_dtype not in (torch.float32, torch.bfloat16, torch.float16)
        or any(t.dtype != torch.float32 or t.device != device for t in tensors)
        or not triton_ascend_ready()
        or any(torch_npu.get_npu_format(t) != 2 for t in tensors)
    ):
        return None

    failure_key = _mhc_kernel_key(post_logits, "magi2_ascend_post_residual")
    if failure_key in _FAILED_MHC_KERNELS:
        return None

    tokens = post_logits.shape[0]
    post_out = post_logits.new_empty((tokens, 4), dtype=out_dtype)
    residual_out = residual_logits.new_empty((tokens, 4, 4), dtype=out_dtype)
    block_tokens = 32
    try:
        _mhc_post_residual_npu_kernel[(triton.cdiv(tokens, block_tokens), 1, 1)](
            *tensors,
            post_out,
            residual_out,
            tokens,
            post_logits.stride(0),
            residual_logits.stride(0),
            scale,
            epsilon,
            ITERATIONS=iterations,
            BLOCK_T=block_tokens,
            enable_fp_fusion=False,
        )
    except Exception as error:
        if _is_mhc_oom_error(error):
            raise
        _cache_mhc_kernel_failure(failure_key, error)
        return None
    return post_out, residual_out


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

    # Temporary calibration hook: dump real sinkhorn inputs for offline
    # op-vs-native comparison. Enabled only via MAGI2_DUMP_SINKHORN_DIR.
    dump_dir = os.environ.get("MAGI2_DUMP_SINKHORN_DIR")
    if dump_dir:
        global _SINKHORN_DUMP_COUNT
        if _SINKHORN_DUMP_COUNT < int(os.environ.get("MAGI2_DUMP_SINKHORN_MAX", "64")):
            os.makedirs(dump_dir, exist_ok=True)
            torch.save(
                gated.detach().clone(),
                os.path.join(dump_dir, f"gated_{os.getpid()}_{_SINKHORN_DUMP_COUNT:04d}.pt"),
            )
            _SINKHORN_DUMP_COUNT += 1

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
    sinkhorn_op: bool,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Eager gating, then eager-or-op Sinkhorn projection.

    Controlled by ``MAGI2_MHC_SINKHORN_IMPL`` (``native``|``op``). The op stage
    falls back to its eager equivalent when unavailable, so this never
    hard-fails; it returns ``None`` only when the tensors are ineligible.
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

    # Stage 2: Sinkhorn projection.
    if sinkhorn_op:
        residual = try_mhc_sinkhorn(gated, iterations=iterations, epsilon=epsilon)
        if residual is not None:
            return post.to(out_dtype), residual.to(out_dtype)
    return post.to(out_dtype), sinkhorn_knopp(gated, iterations, epsilon).to(out_dtype)


_MHC_PRE_DUMP_COUNT = 0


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

    # Real-input calibration hook (mirrors MAGI2_DUMP_SINKHORN_DIR): random-data
    # calibration missed both the sinkhorn transpose/eps semantics and may hide
    # pre-op quirks (the hmix debug output carries a systematic ~0.7 scaling).
    # Gate everything on real dumps before trusting the fusion numerically.
    dump_dir = os.environ.get("MAGI2_DUMP_MHC_PRE_DIR")
    if dump_dir:
        global _MHC_PRE_DUMP_COUNT
        if _MHC_PRE_DUMP_COUNT < int(os.environ.get("MAGI2_DUMP_MHC_PRE_MAX", "32")):
            os.makedirs(dump_dir, exist_ok=True)
            torch.save(
                {
                    "streams": streams.detach().clone(),
                    "phi_t": phi.detach().clone(),
                    "alpha": alpha.detach().clone(),
                    "bias": bias.detach().clone(),
                    "gamma": gamma.detach().clone(),
                    "norm_eps": norm_eps,
                },
                os.path.join(dump_dir, f"pre_{os.getpid()}_{_MHC_PRE_DUMP_COUNT:04d}.pt"),
            )
            _MHC_PRE_DUMP_COUNT += 1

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
        projection remains. Honors ``MAGI2_MHC_SINKHORN_IMPL`` like the split
        path; the Triton gate stage is moot here (the op gated already).
        """
        residual = None
        if not torch.compiler.is_compiling():
            sinkhorn_impl = os.environ.get("MAGI2_MHC_SINKHORN_IMPL", "native").strip().lower()
            if sinkhorn_impl in ("op", "npu", "npu_op"):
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
            if os.environ.get("MAGI2_FUSED_MHC_POST_RESIDUAL", "0").lower() in ("1", "true"):
                output = try_mhc_post_residual(
                    post,
                    residual,
                    scale=self.matmul_scale,
                    iterations=self.sinkhorn_iterations,
                    epsilon=self.sinkhorn_epsilon,
                    out_dtype=out_dtype,
                )
                if output is not None:
                    return output
            # Two-stage split: eager gating, then eager-or-op Sinkhorn.
            sinkhorn_impl = os.environ.get("MAGI2_MHC_SINKHORN_IMPL", "native").strip().lower()
            if sinkhorn_impl in ("op", "npu", "npu_op"):
                output = try_mhc_post_residual_split(
                    post,
                    residual,
                    scale=self.matmul_scale,
                    iterations=self.sinkhorn_iterations,
                    epsilon=self.sinkhorn_epsilon,
                    out_dtype=out_dtype,
                    sinkhorn_op=sinkhorn_impl in ("op", "npu", "npu_op"),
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
