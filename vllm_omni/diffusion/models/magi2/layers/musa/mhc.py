# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""MUSA stream contractions and Base mHC projection for MAGI-2."""

from __future__ import annotations

import torch
from vllm.logger import init_logger

from ..native.mhc import MHCHandler as NativeMHCHandler

logger = init_logger(__name__)


def mhc_project(streams: torch.Tensor, proj: torch.nn.Module) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Compute the FP32 row mean square and logits without expanding the BF16 streams to FP32."""
    if (
        streams.shape[0] == 0
        or proj.num_modality != 1
        or proj.tp_group.world_size != 1
        or proj.weight.dtype != torch.float32
    ):
        return None

    flat = streams.flatten(1)
    try:
        from mate import mhc_prenorm_gemm_sqrsum

        logits, sqrsum = mhc_prenorm_gemm_sqrsum(flat, proj.weight)
    except torch.OutOfMemoryError:
        raise
    except (ImportError, RuntimeError) as exc:
        logger.warning_once("MATE mHC pre-norm unavailable, using Triton and FP32 projection: %s", str(exc))
        return None
    return sqrsum * (1.0 / flat.shape[1]), logits


class MHCHandler(NativeMHCHandler):
    """Retain the original MUSA policy without a hardware branch in common math."""

    def __init__(
        self,
        num_streams: int,
        hidden_size: int,
        *,
        sinkhorn_iterations: int = 20,
        sinkhorn_epsilon: float = 1e-12,
        dtype: torch.dtype = torch.float32,
    ) -> None:
        super().__init__(
            num_streams,
            hidden_size,
            sinkhorn_iterations=sinkhorn_iterations,
            sinkhorn_epsilon=sinkhorn_epsilon,
            dtype=dtype,
        )
        self.fp32_stream_contractions = True


__all__ = ["MHCHandler", "mhc_project"]
