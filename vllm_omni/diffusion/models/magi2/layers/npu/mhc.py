# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in four-stream mHC for MAGI-2 Preview on Ascend 950."""

from __future__ import annotations

from typing import TYPE_CHECKING

import regex as re
import torch
from vllm.logger import init_logger

from vllm_omni.diffusion.layers.mhc import _is_mhc_oom_error
from vllm_omni.platforms.npu import is_a5

from ...common_layers import MHCWeights

if TYPE_CHECKING:
    from ...modeling_magi2 import Magi2TransformerLayer


logger = init_logger(__name__)


def _unsupported(error: RuntimeError | TypeError) -> bool:
    """Allow legacy operator schemas to fall back while propagating execution and allocation failures."""
    if _is_mhc_oom_error(error):
        return False
    message = str(error).lower()
    op = r"\w+::npu_mhc_(?:pre|sinkhorn|post)"
    if re.match(rf"unknown keyword argument '[^']+' for operator '{op}'", message) or re.match(
        rf"{op}\(\) expected at most \d+ argument\(s\) but received \d+ argument\(s\)", message
    ):
        return True
    return isinstance(error, NotImplementedError) or any(
        reason in message for reason in ("unexpected keyword argument", "not implemented for", "unsupported operator")
    )


class PreviewMHC:
    """Run Pre, Sinkhorn and Post together for eligible four-stream branches."""

    def __init__(self) -> None:
        import torch_npu

        self._ops = torch_npu

    def _has_ops(self) -> bool:
        return (
            callable(getattr(self._ops, "get_npu_format", None))
            and callable(getattr(self._ops, "npu_mhc_pre", None))
            and callable(getattr(self._ops, "npu_mhc_sinkhorn", None))
            and callable(getattr(self._ops, "npu_mhc_post", None))
        )

    def _eligible(self, layer: Magi2TransformerLayer, x: torch.Tensor) -> bool:
        norm, handler = layer.mhc_norm, layer.mhc_handler
        return (
            not torch.is_grad_enabled()
            and not torch.are_deterministic_algorithms_enabled()
            and is_a5(x.device)
            and self._has_ops()
            and not torch.is_autocast_enabled(x.device.type)
            and x.ndim == 3
            and x.size(0) > 0
            and x.shape[1:] == (4, 3072)
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and self._ops.get_npu_format(x) == 2
            and norm.num_modality == norm.num_patterns == 1
            and norm.dim == 12288
            and norm.eps == 1e-6
            and norm.out_dtype == handler.dtype == torch.float32
            and handler.sinkhorn_iterations == 20
            and handler.sinkhorn_epsilon == 1e-12
        )

    def _pre(
        self, layer: Magi2TransformerLayer, x: torch.Tensor, branch: str
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Read the current layer's parameters because DLO can reuse storage across layers.

        Use output 5 to round the read gate to BF16 before contraction. Output 0 mixes in FP32.
        """
        names = ("pre", "post", "res")
        alphas = tuple(getattr(layer, f"mhc_alpha_{name}_{branch}") for name in names)
        biases = tuple(getattr(layer, f"mhc_bias_{name}_{branch}") for name in names)
        phi = getattr(layer, f"mhc_phi_fused_{branch}")
        weight = layer.mhc_norm.weight
        if (
            phi.shape != (12288, 24)
            or weight.shape != (12288,)
            or any(a.shape != (1,) for a in alphas)
            or tuple(b.shape for b in biases) != ((4,), (4,), (4, 4))
            or any(t.device != x.device or t.dtype != torch.float32 for t in (phi, weight, *alphas, *biases))
        ):
            return None

        result = self._ops.npu_mhc_pre(
            x,
            phi.T.contiguous(),
            torch.cat(alphas) * layer.mhc_handler.matmul_scale,
            torch.cat([b.flatten() for b in biases]),
            gamma=(weight + 1.0).view(4, 3072),
            norm_eps=layer.mhc_norm.eps,
            hc_eps=0.0,
            out_flag=1,
            inner_precise=0,
        )
        if (
            not isinstance(result, (tuple, list))
            or len(result) < 6
            or not all(isinstance(result[i], torch.Tensor) for i in (1, 2, 5))
        ):
            return None
        read, post, gated = result[5], result[1], result[2]
        if (
            read.shape != x.shape[:2]
            or post.shape != x.shape[:2]
            or gated.shape != (x.size(0), 4, 4)
            or any(t.dtype != torch.float32 or t.device != x.device for t in (read, post, gated))
        ):
            return None
        return read, post, gated

    def _sinkhorn(self, gated: torch.Tensor, iterations: int) -> torch.Tensor | None:
        """Transpose for CANN's opposite first axis and check the zero-epsilon result in prepare."""
        outputs = self._ops.npu_mhc_sinkhorn(
            gated.transpose(1, 2).contiguous(), eps=0.0, num_iters=iterations, out_flag=0
        )
        if not isinstance(outputs, (tuple, list)) or not outputs:
            return None
        matrix = outputs[0]
        if (
            not isinstance(matrix, torch.Tensor)
            or matrix.shape != gated.shape
            or matrix.dtype != gated.dtype
            or matrix.device != gated.device
        ):
            return None
        return matrix.transpose(1, 2).contiguous()

    def prepare(
        self, layer: Magi2TransformerLayer, x: torch.Tensor, branch: str
    ) -> tuple[MHCWeights, torch.Tensor] | None:
        """Check all gates in one scalar decision so the rank can retry before the next collective."""
        if not self._eligible(layer, x):
            return None
        try:
            values = self._pre(layer, x, branch)
            if values is None:
                return None
            read, post, gated = values
            matrix = self._sinkhorn(gated, layer.mhc_handler.sinkhorn_iterations)
        except (RuntimeError, TypeError) as error:
            if not _unsupported(error):
                raise
            logger.warning_once("Incompatible Ascend mHC preparation, using native MAGI-2 ops: %s", str(error))
            return None
        if matrix is None:
            return None

        read, post, matrix = read.to(x.dtype), post.to(x.dtype), matrix.to(x.dtype)
        if not (torch.isfinite(read).all() & torch.isfinite(post).all() & torch.isfinite(matrix).all()):
            logger.warning_once("Non-finite Ascend mHC coefficients, recomputing the branch with native MAGI-2 ops")
            return None
        hin = torch.einsum("tn,tnc->tc", read, x)
        return MHCWeights(post, matrix), hin

    def connect(
        self, layer: Magi2TransformerLayer, x: torch.Tensor, y: torch.Tensor, weights: MHCWeights
    ) -> torch.Tensor:
        """Pass BF16-rounded coefficients to CANN in FP32 with the residual matrix transposed."""
        post, matrix = weights
        if (
            y.shape != (x.size(0), 3072)
            or y.dtype != x.dtype
            or y.device != x.device
            or self._ops.get_npu_format(y) != 2
        ):
            return layer.mhc_handler.hyper_connect(x, y, post, matrix)
        try:
            output = self._ops.npu_mhc_post(
                x, matrix.float().transpose(1, 2).contiguous(), y.contiguous(), post.float()
            )
        except (RuntimeError, TypeError) as error:
            if not _unsupported(error):
                raise
            logger.warning_once("Incompatible Ascend mHC Post, using native MAGI-2 stream mix: %s", str(error))
            return layer.mhc_handler.hyper_connect(x, y, post, matrix)
        if (
            not isinstance(output, torch.Tensor)
            or output.shape != x.shape
            or output.dtype != x.dtype
            or output.device != x.device
        ):
            logger.warning_once("Unexpected Ascend mHC Post output, using native MAGI-2 stream mix")
            return layer.mhc_handler.hyper_connect(x, y, post, matrix)
        return output
