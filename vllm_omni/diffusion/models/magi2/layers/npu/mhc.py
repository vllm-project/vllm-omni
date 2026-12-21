# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Fused four-stream MAGI-2 mHC post-processing for Ascend."""

from __future__ import annotations

import torch
import torch.distributed as dist

from vllm_omni.diffusion.layers.mhc import (
    _FAILED_MHC_KERNELS,
    _cache_mhc_kernel_failure,
    _is_mhc_oom_error,
    _mhc_kernel_key,
    sinkhorn_knopp,
)
from vllm_omni.platforms import current_omni_platform

from ...common_layers import MHCFusedPre, MHCTensorTuple, sinkhorn_epsilon_supported
from ...configuration_magi2 import Magi2NpuOptions
from ...sinkhorn_check import sinkhorn_result_usable
from ..native.mhc import MHCHandler as NativeMHCHandler

if current_omni_platform.is_npu():
    import torch_npu

    HAS_ADD_RMS_NORM_CAST = hasattr(torch_npu, "npu_add_rms_norm_cast")
else:
    HAS_ADD_RMS_NORM_CAST = False


def is_contiguous_nd(tensor: torch.Tensor) -> bool:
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

    h_res = residual_matrix.float().transpose(-2, -1).contiguous()
    h_post = post_coefficients.float()
    try:
        return torch_npu.npu_mhc_post(streams, h_res, branch_output, h_post)
    except Exception as error:
        if _is_mhc_oom_error(error):
            raise
        _cache_mhc_kernel_failure(failure_key, error)
        return None


def _post_residual_shapes_ok(
    post_logits, residual_logits, alpha_post, bias_post, alpha_residual, bias_residual
) -> bool:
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
    """Run transposed zero-damping Sinkhorn and check its output for NaN or infinity."""
    if (
        gated.device.type != "npu"
        or not sinkhorn_epsilon_supported(epsilon)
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
        gated_t = gated.transpose(-1, -2).contiguous()
        result_t = torch_npu.npu_mhc_sinkhorn(
            gated_t,
            eps=0.0,
            num_iters=int(iterations),
            out_flag=0,
        )[0]
    except Exception as error:
        if _is_mhc_oom_error(error):
            raise
        _cache_mhc_kernel_failure(failure_key, error)
        return None

    if not sinkhorn_result_usable(result_t):
        return None
    return result_t.transpose(-1, -2).contiguous()


def _checked_eager_sinkhorn(gated: torch.Tensor, iterations: int, epsilon: float) -> torch.Tensor:
    result = sinkhorn_knopp(gated, iterations, epsilon)
    if not sinkhorn_result_usable(result):
        message = "MAGI-2 Sinkhorn produced non-finite values after eager fallback"
        if dist.is_initialized() and dist.get_world_size() > 1:
            raise SystemExit(message)
        raise FloatingPointError(message)
    return result


def try_mhc_post_residual_split(
    post: MHCTensorTuple,
    residual: MHCTensorTuple,
    *,
    scale: float,
    iterations: int,
    epsilon: float,
    out_dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Eager gating, then SK-op Sinkhorn projection (``MAGI2_NPU_MHC_SINKHORN=1``).

    The op stage falls back to eager when unavailable; returns ``None`` only
    when the tensors are ineligible.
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
        or not _post_residual_shapes_ok(
            post_logits, residual_logits, alpha_post, bias_post, alpha_residual, bias_residual
        )
    ):
        return None

    post = 2.0 * torch.sigmoid(alpha_post * scale * post_logits + bias_post.unsqueeze(0))
    gated = alpha_residual * scale * residual_logits.float() + bias_residual.unsqueeze(0).float()

    residual = try_mhc_sinkhorn(gated, iterations=iterations, epsilon=epsilon)
    if residual is not None:
        return post.to(out_dtype), residual.to(out_dtype)
    return post.to(out_dtype), _checked_eager_sinkhorn(gated, iterations, epsilon).to(out_dtype)


def try_mhc_pre_op(
    streams: torch.Tensor,
    phi: torch.Tensor,
    alpha: torch.Tensor,
    bias: torch.Tensor,
    gamma: torch.Tensor,
    *,
    norm_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
    """RMSNorm + mHC projection + all three gate stages via ``torch_npu.mhc_pre``.

    Returns ``(hin, hpost, hres)`` or ``None`` when ineligible (caller falls
    back to the eager chain). ``alpha`` must be pre-multiplied by
    ``matmul_scale`` (the op does not apply the scale); ``hc_eps`` is 0.0
    because the op applies eps as an entry clamp (native gating has none).
    Gate formulas match native bitwise (<=7.2e-7) under these conventions.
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
        hin, hpost, hres = result[0], result[1], result[2]
    except Exception as error:
        if _is_mhc_oom_error(error):
            raise
        _cache_mhc_kernel_failure(failure_key, error)
        return None
    return hin, hpost, hres


class MHCHandler(NativeMHCHandler):
    """Dispatch MAGI-2 PostResidual to opt-in Ascend kernels or torch_npu mHC ops."""

    options = Magi2NpuOptions()

    def can_use_pre(self, streams: torch.Tensor) -> bool:
        return (
            self.options.mhc_pre
            and not self.fp32_stream_contractions
            and streams.device.type == "npu"
            and not torch.compiler.is_compiling()
            and not torch.is_autocast_enabled(streams.device.type)
            and not (torch.is_grad_enabled() and streams.requires_grad)
            and streams.dtype == torch.bfloat16
            and streams.ndim == 3
            and streams.shape[0] > 0
            and streams.shape[1:] == (4, self.hidden_size)
            and _mhc_kernel_key(streams, "magi2_npu_op_mhc_pre") not in _FAILED_MHC_KERNELS
            and hasattr(torch_npu, "npu_mhc_pre")
            and is_contiguous_nd(streams)
        )

    def compute_logits_fused(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
        phi_scaled: torch.Tensor,
        eps: float,
        ones: torch.Tensor,
    ) -> tuple[MHCTensorTuple, torch.Tensor]:
        """Fused add+RMSNorm+cast via ``npu_add_rms_norm_cast`` (unit gamma, fp32
        internally), gated by ``MAGI2_NPU_ADD_RMS_NORM_CAST`` (default off);
        falls back to the native eager chain otherwise.
        """
        if x1.device.type != "npu" or not HAS_ADD_RMS_NORM_CAST or not self.options.add_rms_norm_cast:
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
        """Fused mHC pre stage (``MAGI2_NPU_MHC_PRE=1``), single-gamma layers only.

        ``alphas`` are the raw parameters; the ``matmul_scale`` fold happens here.
        """
        if not self.options.mhc_pre:
            return None
        if self.fp32_stream_contractions:
            return None
        alpha_pre, alpha_post, alpha_res = alphas
        bias_pre, bias_post, bias_res = biases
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
        """Assemble the post/residual pair from ``npu_mhc_pre`` outputs
        (gating already applied); honors ``MAGI2_NPU_MHC_SINKHORN`` like the
        split path.
        """
        if not torch.compiler.is_compiling() and self.options.sinkhorn:
            residual = try_mhc_sinkhorn(
                gated_residual, iterations=self.sinkhorn_iterations, epsilon=self.sinkhorn_epsilon
            )
            if residual is None:
                residual = _checked_eager_sinkhorn(gated_residual, self.sinkhorn_iterations, self.sinkhorn_epsilon)
        else:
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
            if self.options.sinkhorn:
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
        if not torch.compiler.is_compiling() and self.options.mhc_post:
            self._check_multi(residual_streams)
            output = try_mhc_post_op(residual_streams, branch_output, post_coefficients, residual_matrix)
            if output is not None:
                return output
        return super().hyper_connect(residual_streams, branch_output, post_coefficients, residual_matrix)


__all__ = ["MHCHandler"]
