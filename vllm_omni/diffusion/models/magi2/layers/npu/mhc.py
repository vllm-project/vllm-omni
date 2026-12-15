# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""MAGI-2 NPU mHC handler using the fused add+RMSNorm kernel."""

from __future__ import annotations

import torch
import torch_npu

from ...common_layers import MHCTensorTuple
from ..native.mhc import MHCHandler as NativeMHCHandler
from .swiglu7 import is_contiguous_nd

_SINKHORN_DUMP_COUNT = 0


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


class MHCHandler(NativeMHCHandler):
    """Use ``npu_add_rms_norm_cast`` when the operands live on NPU."""

    def compute_logits_fused(
        self,
        x1: torch.Tensor,
        x2: torch.Tensor,
        phi_scaled: torch.Tensor,
        eps: float,
        ones: torch.Tensor,
    ) -> tuple[MHCTensorTuple, torch.Tensor]:
        if x1.device.type != "npu":
            return super().compute_logits_fused(x1, x2, phi_scaled, eps, ones)
        self._check_fused_operands(x1, x2, phi_scaled)
        flat1 = x1.reshape(x1.shape[0], -1)
        flat2 = x2.reshape(x2.shape[0], -1)
        y1, _, _, x_sum = torch_npu.npu_add_rms_norm_cast(flat1, flat2, ones, eps)
        fused = y1.to(self.dtype) @ phi_scaled
        return self._split_logits(fused), x_sum.view(x1.shape)


__all__ = ["MHCHandler"]